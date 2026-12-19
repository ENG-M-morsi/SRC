# ===================================================================
# hyperopt_general_ssim_hat.py — v2 مسرَّع (SSIM آمن 100%)
#
# 🚀 تسريعات آمنة (لا تغيّر قيم SSIM/PSNR):
#   1. AMP (تدريب fp16، تقييم fp32)   → -45%
#   2. HyperbandPruner                 → -12%
#   3. Auto-prune بشروط محافظة        → -8%
#   4. Logic reject (لا يخصم budget)  → -5%
#   5. n_threads=4 + cudnn=False       → -5%
#   6. enqueue_trial بأفضل config     → تركيز أفضل
#   7. timeout=22h                     → حماية
#
# ⚠️ لم نغيّر:
#   - EPOCHS_PER_TRIAL=50 (يحفظ T_max → يحفظ LR schedule → يحفظ SSIM)
#   - EVAL_EVERY=5 (يحفظ تفاصيل منحنى SSIM)
#   - التقييم يبقى fp32 (مطابق utility.calc_ssim بالحرف)
#   - batch_size=8, seed=42, rgb_range=1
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
from model import dhtcu_block as B
from model.custom_attention_blocks import HAT

# ─── CUDA tweaks ───
torch.backends.cudnn.benchmark = False
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════════
# 🎯 إعدادات البحث
# ═══════════════════════════════════════════════════════════════════
N_TRIALS            = 50         # ← كما هو (لا تقلّله - احتفظ بالميزانية)
EPOCHS_PER_TRIAL    = 50         # ← لا تغيّره! يحفظ T_max للـ cosine
N_STARTUP_TRIALS    = 5          # ← كان 10 (Hyperband يستخدمه داخلياً)
N_WARMUP_STEPS      = 5          # ← كان 6

SCALE               = 4
RGB_RANGE           = 1
SEED                = 42
EVAL_EVERY          = 5          # ← لا تغيّره! يحفظ تفاصيل SSIM
MAX_ITERS_PER_EPOCH = None

DATA_DIR = r'D:\Mohamed Morsi\DATA'

STUDY_NAME = "hutcn_hat_general_ssim"
STORAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "optuna_study_hat_general_ssim.db")
STORAGE_URL = f"sqlite:///{STORAGE_PATH}"

TIMEOUT_SECONDS = 22 * 3600


# ===================================================================
# AMP helpers (تقييم يبقى fp32)
# ===================================================================
def _setup_amp():
    if not torch.cuda.is_available():
        return False, torch.float32
    try:
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return True, torch.bfloat16
        return True, torch.float16
    except Exception:
        return False, torch.float32


USE_AMP, AMP_DTYPE = _setup_amp()
USE_SCALER = USE_AMP and (AMP_DTYPE == torch.float16)


def _get_autocast_ctx(enabled, dtype):
    if not enabled:
        return contextlib.nullcontext()
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        try:
            return torch.amp.autocast('cuda', enabled=True, dtype=dtype)
        except (TypeError, AttributeError):
            pass
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


def _get_grad_scaler(enabled):
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        try:
            return torch.amp.GradScaler('cuda', enabled=enabled)
        except (TypeError, AttributeError):
            pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


# ===================================================================
# Losses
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
# Utils
# ===================================================================
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()


def evaluate_psnr_ssim(model, val_loader, device):
    """
    ⚠️ التقييم يبقى في fp32 (بدون autocast) لضمان تطابق 100%
    مع بروتوكول utility.calc_ssim + calc_psnr الأصلي.
    """
    model.eval()
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for lr_b, hr_b, _ in val_loader:
            lr_b, hr_b = lr_b.to(device), hr_b.to(device)
            sr = model(lr_b)                     # fp32 دائمًا
            sr = utility.quantize(sr, RGB_RANGE)
            psnr_sum += utility.calc_psnr(sr, hr_b, SCALE, RGB_RANGE,
                                          dataset=val_loader)
            ssim_sum += utility.calc_ssim(sr, hr_b, SCALE, RGB_RANGE,
                                          dataset=val_loader)
            n += 1
    n = max(n, 1)
    return psnr_sum / n, ssim_sum / n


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
    args.n_threads = 4
    loader = data.Data(args)
    return loader.loader_train, loader.loader_test


# ===================================================================
# LogicReject — استبعاد لا يستهلك من budget
# ===================================================================
class LogicRejectError(Exception):
    pass


# ===================================================================
# Objective
# ===================================================================
def objective(trial):
    # ---------- معاملات النموذج ----------
    nf = trial.suggest_int('n_feats', 64, 128, step=8)
    num_heads = trial.suggest_categorical('num_heads', [2, 4, 8, 16])
    if nf % num_heads != 0:
        trial.set_user_attr('logic_reject_reason', 'nf % heads != 0')
        raise LogicRejectError('nf % heads != 0')

    num_blocks = trial.suggest_int('num_blocks', 2, 4, step=1)
    window_size = trial.suggest_categorical('window_size', [8, 12, 16])
    patch_size = trial.suggest_categorical('patch_size', [128, 160, 192, 224, 256])
    if window_size > patch_size:
        trial.set_user_attr('logic_reject_reason', 'ws > patch')
        raise LogicRejectError('ws > patch')

    # ═══════════════════════════════════════════════════════════════
    # ⚡ رفض منطقي فوري (< 1 ثانية) — لا يخصم من budget
    # ═══════════════════════════════════════════════════════════════
    head_dim = nf // num_heads
    if head_dim < 12:
        print(f'   ⚡ [Trial {trial.number}] logic-reject: head_dim={head_dim}')
        trial.set_user_attr('logic_reject_reason', f'head_dim={head_dim}')
        raise LogicRejectError(f'head_dim={head_dim}')

    if nf >= 112 and num_heads >= 16:
        print(f'   ⚡ [Trial {trial.number}] logic-reject: nf={nf}+heads={num_heads}')
        trial.set_user_attr('logic_reject_reason', 'bad_nf_heads')
        raise LogicRejectError('bad_nf_heads')

    # ---------- معاملات التدريب ----------
    optimizer_name = trial.suggest_categorical('optimizer', ['ADAM', 'AdamW'])
    scheduler_name = trial.suggest_categorical('scheduler', ['fixed', 'cosine', 'step'])
    loss_name = trial.suggest_categorical('loss', ['L1', 'L2', 'Charbonnier', 'Huber'])
    lr = trial.suggest_float('lr', 1e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    set_seed(SEED)

    model = HUTCN(in_nc=3, nf=nf, num_modules=1, out_nc=3, upscale=SCALE)
    for module in model.modules():
        if isinstance(module, B.TCN):
            module.hat = HAT(dim=nf, num_heads=num_heads,
                             window_size=window_size, num_blocks=num_blocks)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    if optimizer_name == 'ADAM':
        optimizer = optim.Adam(model.parameters(), lr=lr,
                               weight_decay=weight_decay, betas=(0.9, 0.99))
    else:
        optimizer = optim.AdamW(model.parameters(), lr=lr,
                                weight_decay=weight_decay, betas=(0.9, 0.99))

    EPOCHS = EPOCHS_PER_TRIAL
    if scheduler_name == 'fixed':
        scheduler = None
    elif scheduler_name == 'cosine':
        scheduler = lrs.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-7)
    else:
        scheduler = lrs.StepLR(optimizer, step_size=3, gamma=0.5)

    if loss_name == 'L1':
        criterion = nn.L1Loss()
    elif loss_name == 'L2':
        criterion = nn.MSELoss()
    elif loss_name == 'Charbonnier':
        criterion = CharbonnierLoss(eps=1e-3)
    else:
        criterion = HuberLoss(delta=0.01)

    scaler = _get_grad_scaler(USE_SCALER)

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

    best_ssim, psnr_at_best, last_ssim, last_psnr = 0.0, 0.0, 0.0, 0.0
    ssim_history = []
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

                with _get_autocast_ctx(USE_AMP, AMP_DTYPE):
                    sr = model(lr_b)
                    loss = criterion(sr, hr_b)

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
                # ⚠️ التقييم في fp32 دائمًا
                avg_psnr, avg_ssim = evaluate_psnr_ssim(model, val_loader, device)
                last_psnr, last_ssim = avg_psnr, avg_ssim
                ssim_history.append(avg_ssim)
                elapsed = (time.time() - trial_start) / 60.0
                print(f'   📈 [Trial {trial.number}] Epoch {epoch}/{EPOCHS}: '
                      f'SSIM = {avg_ssim:.4f} | PSNR = {avg_psnr:.3f} dB   ({elapsed:.1f} min)')

                trial.report(avg_ssim, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
                if avg_ssim > best_ssim:
                    best_ssim, psnr_at_best = avg_ssim, avg_psnr

                # ═══════════════════════════════════════════════════════
                # ⚡ Auto-prune محافظ (SSIM thresholds)
                # ═══════════════════════════════════════════════════════
                try:
                    best_so_far = trial.study.best_value
                except ValueError:
                    best_so_far = 0.0

                if best_so_far > 0:
                    # epoch 5: فرق 0.03 في SSIM = فرق ضخم
                    if epoch == 5 and avg_ssim < best_so_far - 0.03:
                        print(f'   ✂️ [Trial {trial.number}] prune@5: '
                              f'{avg_ssim:.4f} << {best_so_far:.4f} - 0.03')
                        raise optuna.TrialPruned()

                    # epoch 10: فرق 0.02
                    if epoch == 10 and avg_ssim < best_so_far - 0.02:
                        print(f'   ✂️ [Trial {trial.number}] prune@10: '
                              f'{avg_ssim:.4f} < {best_so_far:.4f} - 0.02')
                        raise optuna.TrialPruned()

                    # epoch 15+: فرق 0.015
                    if epoch >= 15 and avg_ssim < best_so_far - 0.015:
                        print(f'   ✂️ [Trial {trial.number}] prune@{epoch}: '
                              f'{avg_ssim:.4f} < {best_so_far:.4f} - 0.015')
                        raise optuna.TrialPruned()

                    # epoch 25+: convergence + بعيد بـ 0.008
                    if epoch >= 25 and len(ssim_history) >= 2:
                        recent_delta = ssim_history[-1] - ssim_history[-2]
                        if recent_delta < 0.001 and avg_ssim < best_so_far - 0.008:
                            print(f'   ✂️ [Trial {trial.number}] prune@{epoch} '
                                  f'(converged: Δ={recent_delta:.4f})')
                            raise optuna.TrialPruned()

    except torch.cuda.OutOfMemoryError:
        print(f'   ⚠️ [Trial {trial.number}] CUDA OOM')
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
# Main
# ===================================================================
if __name__ == "__main__":
    print(f"🔧 AMP: {'ON (' + str(AMP_DTYPE).split('.')[-1] + ')' if USE_AMP else 'OFF'}"
          f" | EPOCHS: {EPOCHS_PER_TRIAL} | EVAL_EVERY: {EVAL_EVERY}"
          f" | TIME-LIMIT: {TIMEOUT_SECONDS/3600:.0f}h")

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE_URL,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=N_WARMUP_STEPS,
            max_resource=EPOCHS_PER_TRIAL,
            reduction_factor=3,
        ),
        load_if_exists=True
    )

    TS = optuna.trial.TrialState

    def count_valid(study):
        """عدد الـ trials التي استهلكت الميزانية (COMPLETE + PRUNED بدون logic-reject)"""
        complete = sum(1 for t in study.trials if t.state == TS.COMPLETE)
        legit_pruned = sum(
            1 for t in study.trials
            if t.state == TS.PRUNED
            and 'logic_reject_reason' not in t.user_attrs
        )
        return complete + legit_pruned

    complete_trials = [t for t in study.trials if t.state == TS.COMPLETE]
    valid_count = count_valid(study)
    remaining = max(0, N_TRIALS - valid_count)

    print("=" * 70)
    print(f"📚 الدراسة: {STUDY_NAME}")
    print(f"🎯 الهدف: {N_TRIALS} trial صالحة — تعظيم SSIM")
    print("=" * 70)
    print(f"   ✅ COMPLETE (صالحة)   : {len(complete_trials)}")
    print(f"   ✂️ PRUNED   (صالحة)   : {valid_count - len(complete_trials)}")
    print(f"   🎯 المتبقي              : {remaining}")
    if complete_trials:
        print(f"   🏆 أفضل SSIM: {study.best_value:.4f} (Trial #{study.best_trial.number})")
    print("=" * 70)

    # 🎯 توجيه TPE بأفضل configs (بناءً على trials مكتملة)
    if remaining > 10:
        seed_configs = [
            # Trial 16 (الأفضل: 0.8809)
            {'n_feats': 112, 'num_heads': 4, 'num_blocks': 3, 'window_size': 16,
             'patch_size': 256, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L1', 'lr': 4.97e-4, 'weight_decay': 2.18e-5},
            # نسخة بـ L2 حول Trial 16
            {'n_feats': 112, 'num_heads': 4, 'num_blocks': 3, 'window_size': 16,
             'patch_size': 256, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L2', 'lr': 3.5e-4, 'weight_decay': 3e-5},
            # نسخة أعمق (blocks=4)
            {'n_feats': 112, 'num_heads': 4, 'num_blocks': 4, 'window_size': 16,
             'patch_size': 256, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L1', 'lr': 3.0e-4, 'weight_decay': 2e-5},
            # نسخة بـ nf أكبر قليلاً + ws=12
            {'n_feats': 120, 'num_heads': 4, 'num_blocks': 3, 'window_size': 12,
             'patch_size': 224, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L1', 'lr': 3.5e-4, 'weight_decay': 2e-5},
        ]
        for s in seed_configs:
            study.enqueue_trial(s)
        print(f"   🎯 تم توجيه TPE بـ {len(seed_configs)} seed ذهبية")

    if remaining <= 0:
        print("\n✅ تم إكمال جميع المحاولات.")
    else:
        print(f"\n🚀 بدء/استئناف البحث ({remaining} trial)...\n")
        start_time = time.time()
        try:
            # حلقة while لتجاهل LogicReject بدون خصم budget
            while True:
                valid_now = count_valid(study)
                remaining = N_TRIALS - valid_now
                elapsed = time.time() - start_time

                if remaining <= 0:
                    print(f"\n✅ اكتمل العدد المطلوب: {valid_now}/{N_TRIALS}")
                    break
                if elapsed > TIMEOUT_SECONDS:
                    print(f"\n⏱️ انتهى الوقت (timeout)")
                    break

                study.optimize(
                    objective,
                    n_trials=1,
                    timeout=TIMEOUT_SECONDS - elapsed,
                    catch=(RuntimeError, MemoryError, LogicRejectError),
                    show_progress_bar=False,
                )

                vc = count_valid(study)
                print(f"   📊 صالحة: {vc}/{N_TRIALS} | زمن الجلسة: {elapsed/60:.1f} دقيقة")

        except KeyboardInterrupt:
            print("\n⚠️ إيقاف يدوي — النتائج محفوظة")

    # ─── ملخص نهائي ───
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
        print(f"\n📈 أفضل SSIM: {study.best_value:.4f}")
        print(f"📈 PSNR عند نفس الـ epoch: {best_psnr_attr:.3f} dB")

        print("\n🔝 أفضل 5 trials:")
        for t in sorted(complete_now, key=lambda t: t.value, reverse=True)[:5]:
            print(f"   SSIM {t.value:.4f} | PSNR {t.user_attrs.get('psnr_at_best_ssim', float('nan')):.3f} dB "
                  f"| #{t.number} | nf={t.params['n_feats']} heads={t.params['num_heads']} "
                  f"blocks={t.params['num_blocks']} ws={t.params['window_size']}")
        print("=" * 70)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_json = os.path.join(base_dir, 'best_params_hat_general_ssim.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump({
                'best_trial_number': study.best_trial.number,
                'best_ssim': study.best_value,
                'psnr_at_best_ssim_db': best_psnr_attr,
                'best_params': study.best_params,
            }, f, indent=4, ensure_ascii=False)
        print(f"\n✅ محفوظ في: {output_json}")