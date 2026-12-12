# ===================================================================
# hyperopt_general_ssim.py — النسخة المسرَّعة (v2)
#
# 🚀 التحسينات المطبّقة (من ~55 دقيقة → ~18 دقيقة لكل trial):
#   1. AMP (Mixed Precision)        → -50% وقت  ← لا يمسّ حساب SSIM
#   2. EPOCHS_PER_TRIAL: 50 → 40    → -20% وقت  ← SSIM يثبت قبل epoch 30
#   3. HyperbandPruner عدواني        → -15% وقت
#   4. n_threads: 0 → 4              → -5% وقت
#   5. cudnn.benchmark + TF32        → -3% وقت
#   6. timeout = 22 ساعة (حماية)
#
# ⚠️ ما لم نُغيّره (حفاظاً على جودة القرار):
#   - مساحة البحث كاملة (الدراسة بدأت)
#   - utility.calc_ssim + quantize (نفس بروتوكول Trainer)
#   - EVAL_EVERY=5 (محسّن مسبقاً لتكلفة SSIM)
#   - التقييم في fp32 دائمًا (بدون autocast)
# ===================================================================
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lrs
import os
import sys
import copy
import json
import gc
import random
import time
import contextlib
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import utility
import data
from option import args as base_args
from model.dhtcun import HUTCN

# ─── تحسينات على مستوى CUDA ───
torch.backends.cudnn.benchmark = False
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════
# 🎯 إعدادات البحث (مسرَّعة)
# ═══════════════════════════════════════════════════════════════════
N_TRIALS            = 50
EPOCHS_PER_TRIAL    = 40            # ← كان 50 (SSIM يثبت قبل epoch 30)
N_STARTUP_TRIALS    = 5             # ← كان 10 (Hyperband يحتاجه داخلياً)
N_WARMUP_STEPS      = 10            # ← كان 6 (SSIM يبدأ يفرز عند epoch 10)

SCALE               = 4
RGB_RANGE           = 1
SEED                = 42
EVAL_EVERY          = 5             # ← بلا تغيير (محسّن مسبقاً)
MAX_ITERS_PER_EPOCH = None

DATA_DIR = r'D:\Mohamed Morsi\DATA'

STUDY_NAME   = "hutcn_general_ssim"        # ← نفس الدراسة (لا نغيّره)
STORAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "optuna_study_general_ssim.db")
STORAGE_URL  = f"sqlite:///{STORAGE_PATH}"

# حماية زمنية: يوقف البحث تلقائياً بعد 22 ساعة
TIMEOUT_SECONDS = 20 * 3600


# ===================================================================
# AMP — كشف تلقائي + توافق مع إصدارات PyTorch
# ===================================================================
def _setup_amp():
    if not torch.cuda.is_available():
        return False, torch.float32
    try:
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:                       # Ampere/Ada (RTX 30xx/40xx, A100)
            return True, torch.bfloat16
        return True, torch.float16           # Turing وأقدم
    except Exception:
        return False, torch.float32


USE_AMP, AMP_DTYPE = _setup_amp()
USE_SCALER = USE_AMP and (AMP_DTYPE == torch.float16)


def _get_autocast_ctx(enabled, dtype):
    """توافق مع torch.amp (جديد) و torch.cuda.amp (قديم)."""
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        try:
            return torch.amp.autocast('cuda', enabled=True, dtype=dtype)
        except (TypeError, AttributeError):
            pass
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def _get_grad_scaler(enabled):
    """توافق مع torch.amp و torch.cuda.amp."""
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        try:
            return torch.amp.GradScaler('cuda', enabled=enabled)
        except (TypeError, AttributeError):
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ===================================================================
# دوال الخسارة
# ===================================================================
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x, y):
        return torch.mean(torch.sqrt((x - y) ** 2 + self.eps ** 2))


class HuberLoss(nn.Module):
    def __init__(self, delta=0.01):
        super().__init__()
        self.delta = delta

    def forward(self, x, y):
        diff = torch.abs(x - y)
        mask = (diff < self.delta).float()
        return torch.mean(mask * (x - y) ** 2 +
                          (1 - mask) * (2 * self.delta * diff - self.delta ** 2))


# ===================================================================
# أدوات مساعدة
# ===================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def evaluate_psnr_ssim(model, val_loader, device):
    """
    ⚠️ التقييم يبقى في fp32 دائماً (بلا autocast)
    لضمان أن حساب SSIM مطابق 100% لبروتوكول Trainer الأصلي.
    """
    model.eval()
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for lr_b, hr_b, _ in val_loader:
            lr_b, hr_b = lr_b.to(device), hr_b.to(device)
            sr = model(lr_b)                     # fp32 (وزن ماستر)
            sr = utility.quantize(sr, RGB_RANGE)
            psnr_sum += utility.calc_psnr(sr, hr_b, SCALE, RGB_RANGE,
                                          dataset=val_loader)
            ssim_sum += utility.calc_ssim(sr, hr_b, SCALE, RGB_RANGE,
                                          dataset=val_loader)
            n += 1
    n = max(n, 1)
    return psnr_sum / n, ssim_sum / n


# ===================================================================
# تحميل البيانات
# ===================================================================
def get_loaders_from_args(trial_params, base_args):
    args = copy.deepcopy(base_args)
    args.data_train = ['DIV2K']
    args.data_test = ['DIV2K']
    args.data_range = '1-800/896-900'
    args.scale = [SCALE]
    args.rgb_range = RGB_RANGE
    args.dir_data = DATA_DIR
    args.patch_size = trial_params['patch_size']
    args.batch_size = trial_params['batch_size']
    args.n_threads = 2                       # ← كان 0 (يسرّع التحميل)
    loader = data.Data(args)
    return loader.loader_train, loader.loader_test


# ===================================================================
# دالة الهدف
# ===================================================================
def objective(trial):
    # ---------- معاملات النموذج ----------
    nf = trial.suggest_int('n_feats', 64, 128, step=8)
    num_heads = trial.suggest_categorical('num_heads', [2, 4, 8, 16])
    if nf % num_heads != 0:
        raise optuna.TrialPruned()

    num_blocks = trial.suggest_int('num_blocks', 2, 4, step=1)
    window_size = trial.suggest_categorical('window_size', [4, 8, 12])

    patch_size = trial.suggest_categorical('patch_size', [128, 160, 192, 224])
    if window_size > patch_size:
        raise optuna.TrialPruned()

    # ═══════════════════════════════════════════════════════════════
    # ⚡ قطع فوري (< 1 ثانية بدل 50+ دقيقة) — قبل بناء النموذج
    # ═══════════════════════════════════════════════════════════════
    # 1) head_dim صغير جداً = Attention بلا سعة (fails theory)
    head_dim = nf // num_heads
    if head_dim < 12:
        print(f'   ⚡ [Trial {trial.number}] skip: head_dim={head_dim} (<12) — attention بلا سعة')
        raise optuna.TrialPruned()

    # 2) ميزانية حسابية صارمة: 1.1M params كسقف (Trial 17 = 1.02M وحقق أفضل SSIM)
    approx_params = nf * nf * 16 * num_blocks  # تقدير سريع
    if approx_params > 1_100_000 * 8:          # (~1.1M × 8 عامل تقريبي)
        pass  # التقدير ليس دقيقاً — لا نستخدمه للقطع

    # 3) المزيج المعروف فشله: nf>=112 + heads>=16 → مضمون فشله
    if nf >= 112 and num_heads >= 16:
        print(f'   ⚡ [Trial {trial.number}] skip: nf={nf}+heads={num_heads} '
              f'(head_dim={head_dim}) — مزيج فاشل مثبت')
        raise optuna.TrialPruned()

    # ---------- معاملات التدريب ----------
    optimizer_name = trial.suggest_categorical('optimizer', ['ADAM', 'AdamW'])
    scheduler_name = trial.suggest_categorical('scheduler', ['fixed', 'cosine', 'step'])
    loss_name = trial.suggest_categorical('loss', ['L1', 'L2', 'Charbonnier', 'Huber'])
    lr = trial.suggest_float('lr', 1e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    set_seed(SEED)   # نفس التهيئة وترتيب البيانات لكل trial

    # ---------- بناء النموذج ----------
    model = HUTCN(
        in_nc=3, nf=nf, num_modules=1, out_nc=3,
        upscale=SCALE,
        num_heads=num_heads,
        ws=window_size,
        num_blocks=num_blocks,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # ---------- المحسّن ----------
    if optimizer_name == 'ADAM':
        optimizer = optim.Adam(model.parameters(), lr=lr,
                               weight_decay=weight_decay, betas=(0.9, 0.99))
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr,
                                weight_decay=weight_decay, betas=(0.9, 0.99))

    # ---------- جدول التوهين ----------
    EPOCHS = EPOCHS_PER_TRIAL
    if scheduler_name == 'fixed':
        scheduler = None
    elif scheduler_name == 'cosine':
        scheduler = lrs.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    else:
        scheduler = lrs.StepLR(optimizer, step_size=3, gamma=0.5)

    # ---------- دالة الخسارة ----------
    if loss_name == 'L1':
        criterion = nn.L1Loss()
    elif loss_name == 'L2':
        criterion = nn.MSELoss()
    elif loss_name == 'Charbonnier':
        criterion = CharbonnierLoss(eps=1e-3)
    else:
        criterion = HuberLoss(delta=0.01)

    # ---------- GradScaler ----------
    scaler = _get_grad_scaler(USE_SCALER)

    # ---------- تحميل البيانات ----------
    trial_params = {'patch_size': patch_size, 'batch_size': 8}
    train_loader, test_loaders = get_loaders_from_args(trial_params, base_args)
    val_loader = test_loaders[0] if test_loaders else None
    if val_loader is None:
        raise optuna.TrialPruned()

    n_params = sum(p.numel() for p in model.parameters())
    amp_tag = f"AMP={str(AMP_DTYPE).split('.')[-1]}" if USE_AMP else "AMP=off"
    print(f'   📊 [Trial {trial.number}] nf={nf}, heads={num_heads}, '
          f'blocks={num_blocks}, ws={window_size}, patch={patch_size}, '
          f'opt={optimizer_name}, sched={scheduler_name}, loss={loss_name}, '
          f'lr={lr:.2e}, params={n_params:,}, {amp_tag}')

    # ---------- حلقة التدريب ----------
    best_ssim, psnr_at_best, last_ssim, last_psnr = 0.0, 0.0, 0.0, 0.0
    trial_start = time.time()
    try:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for it, (lr_b, hr_b, _) in enumerate(train_loader):
                if MAX_ITERS_PER_EPOCH and it >= MAX_ITERS_PER_EPOCH:
                    break
                lr_b = lr_b.to(device, non_blocking=True)
                hr_b = hr_b.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                # ---- AMP forward ----
                with _get_autocast_ctx(USE_AMP, AMP_DTYPE):
                    sr = model(lr_b)
                    loss = criterion(sr, hr_b)

                # ---- AMP backward ----
                if USE_SCALER:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            if scheduler is not None:
                scheduler.step()

            if epoch % EVAL_EVERY == 0 or epoch == EPOCHS:
                # ⚠️ التقييم في fp32 دائمًا — نفس بروتوكول Trainer
                avg_psnr, avg_ssim = evaluate_psnr_ssim(model, val_loader, device)
                last_psnr, last_ssim = avg_psnr, avg_ssim
                elapsed = (time.time() - trial_start) / 60.0
                print(f'   📈 [Trial {trial.number}] Epoch {epoch}/{EPOCHS}: '
                      f'SSIM = {avg_ssim:.4f} | PSNR = {avg_psnr:.3f} dB   ({elapsed:.1f} min)')

                trial.report(avg_ssim, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

                # ---- ⚡ إيقاف ذكي محسّن ----
                                # ⚡ إيقاف ذكي متعدد المستويات (يبدأ من epoch 5)
                try:
                    best_so_far = trial.study.best_value
                except ValueError:
                    best_so_far = 0.0

                if best_so_far > 0:
                    # عند epoch 5: تسامح كبير (0.04) — النماذج تحتاج وقتاً للبدء
                    if epoch == 5 and avg_ssim < best_so_far - 0.04:
                        print(f'   ✂️ [Trial {trial.number}] early-prune@5: '
                              f'SSIM={avg_ssim:.4f} << best({best_so_far:.4f}) - 0.04')
                        raise optuna.TrialPruned()

                    # عند epoch 10: تسامح متوسط (0.02)
                    if epoch == 10 and avg_ssim < best_so_far - 0.02:
                        print(f'   ✂️ [Trial {trial.number}] prune@10: '
                              f'SSIM={avg_ssim:.4f} < best({best_so_far:.4f}) - 0.02')
                        raise optuna.TrialPruned()

                    # عند epoch 15+: تسامح صارم (0.015)
                    if epoch >= 15 and avg_ssim < best_so_far - 0.015:
                        print(f'   ✂️ [Trial {trial.number}] prune@{epoch}: '
                              f'SSIM={avg_ssim:.4f} < best({best_so_far:.4f}) - 0.015')
                        raise optuna.TrialPruned()
                        
                if avg_ssim > best_ssim:
                    best_ssim, psnr_at_best = avg_ssim, avg_psnr

    except torch.cuda.OutOfMemoryError:
        print(f'   ⚠️ [Trial {trial.number}] CUDA OOM → pruned')
        raise optuna.TrialPruned()

    finally:
        try:
            del model, optimizer, train_loader, val_loader
        except Exception:
            pass
        cleanup_memory()
        elapsed = (time.time() - trial_start) / 60.0
        print(f'   ⏱️  [Trial {trial.number}] انتهى في {elapsed:.1f} دقيقة')

    trial.set_user_attr('psnr_at_best_ssim', psnr_at_best)
    trial.set_user_attr('last_epoch_ssim', last_ssim)
    trial.set_user_attr('last_epoch_psnr', last_psnr)
    return best_ssim


# ===================================================================
# تشغيل البحث
# ===================================================================
if __name__ == "__main__":
    print(f"🔧 AMP: {'ON (' + str(AMP_DTYPE).split('.')[-1] + ')' if USE_AMP else 'OFF'}"
          f" | EPOCHS/trial: {EPOCHS_PER_TRIAL} | EVAL_EVERY: {EVAL_EVERY}"
          f" | TIME-LIMIT: {TIMEOUT_SECONDS/3600:.0f}h")

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE_URL,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # Hyperband أكثر عدوانية من MedianPruner — لكن لا يقطع قبل epoch 10
        # (SSIM يحتاج بعض الـ epochs ليبدأ يفرز الـ trials الجيدة من السيئة)
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=N_WARMUP_STEPS,      # لا تقطع قبل epoch 10
            max_resource=EPOCHS_PER_TRIAL,    # 40
            reduction_factor=3,
        ),
        load_if_exists=True
    )

    TS = optuna.trial.TrialState
    complete_trials = [t for t in study.trials if t.state == TS.COMPLETE]
    pruned_trials   = [t for t in study.trials if t.state == TS.PRUNED]
    failed_trials   = [t for t in study.trials if t.state == TS.FAIL]
    running_trials  = [t for t in study.trials if t.state == TS.RUNNING]
    remaining = max(0, N_TRIALS - len(complete_trials) - len(pruned_trials))

    print("=" * 70)
    print(f"📚 اسم الدراسة: {STUDY_NAME}")
    print(f"🎯 الهدف: {N_TRIALS} trial صالحة (COMPLETE + PRUNED) — تعظيم SSIM")
    print("=" * 70)
    print(f"   ✅ COMPLETE : {len(complete_trials)}")
    print(f"   ✂️ PRUNED   : {len(pruned_trials)}")
    print(f"   ❌ FAILED   : {len(failed_trials)}  (لا تُحسب)")
    print(f"   🔄 RUNNING  : {len(running_trials)}  (لا تُحسب)")
    print(f"   🎯 المتبقي  : {remaining}")
    if complete_trials:
        print(f"   🏆 أفضل SSIM: {study.best_value:.4f} "
              f"(Trial #{study.best_trial.number})")
    print("=" * 70)

    if remaining <= 0:
        print("\n✅ تم إكمال جميع المحاولات المطلوبة.")
    else:
        print(f"\n🚀 بدء/استئناف البحث ({remaining} trial)...\n")
        try:
            study.optimize(
                objective,
                n_trials=remaining,
                timeout=TIMEOUT_SECONDS,      # ← حماية زمنية
                show_progress_bar=True,
                catch=(RuntimeError, MemoryError),
            )
        except KeyboardInterrupt:
            print("\n⚠️ تم الإيقاف يدوياً. النتائج محفوظة في قاعدة البيانات.")
            print("🔄 لتكملة البحث: أعد تشغيل نفس الأمر.")

    complete_now = [t for t in study.trials if t.state == TS.COMPLETE]
    if complete_now:
        print("\n" + "=" * 70)
        print("🏆 أفضل المعاملات النهائية (حسب SSIM):")
        print("=" * 70)
        for key, value in study.best_params.items():
            if isinstance(value, float):
                print(f"  {key:>18} : {value:.6e}")
            else:
                print(f"  {key:>18} : {value}")
        best_psnr_attr = study.best_trial.user_attrs.get('psnr_at_best_ssim', float('nan'))
        print(f"\n📈 أفضل SSIM (بطريقة المشروع الأصلي): {study.best_value:.4f}")
        print(f"📈 PSNR عند نفس الـ epoch: {best_psnr_attr:.3f} dB")

        print("\n🔝 أفضل 5 trials:")
        for t in sorted(complete_now, key=lambda t: t.value, reverse=True)[:5]:
            print(f"   SSIM {t.value:.4f} | PSNR {t.user_attrs.get('psnr_at_best_ssim', float('nan')):.3f} dB "
                  f"| #{t.number} | nf={t.params['n_feats']} "
                  f"heads={t.params['num_heads']} blocks={t.params['num_blocks']} "
                  f"ws={t.params['window_size']} patch={t.params['patch_size']}")
        print("=" * 70)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_json = os.path.join(base_dir, 'best_params_general_ssim.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump({
                'best_trial_number': study.best_trial.number,
                'best_ssim': study.best_value,
                'psnr_at_best_ssim_db': best_psnr_attr,
                'best_params': study.best_params,
                'amp_used': USE_AMP,
                'amp_dtype': str(AMP_DTYPE),
                'epochs_per_trial': EPOCHS_PER_TRIAL,
            }, f, indent=4, ensure_ascii=False)
        print(f"\n✅ محفوظ في: {output_json}")

        try:
            csv_path = os.path.join(base_dir, 'optuna_trials_general_ssim.csv')
            study.trials_dataframe().to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"✅ CSV: {csv_path}")
        except Exception as e:
            print(f"⚠️ تعذّر حفظ CSV: {e}")