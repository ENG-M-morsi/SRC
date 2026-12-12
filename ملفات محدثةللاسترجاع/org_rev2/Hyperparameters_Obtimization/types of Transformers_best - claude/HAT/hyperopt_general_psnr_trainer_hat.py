# ===================================================================
# hyperopt_general_psnr_trainer_hat.py — نسخة مسرَّعة (v2)
#
# 🚀 تحسينات مبنية على دروس البحث السابق:
#   1. AMP تلقائي (bf16/fp16)         → -50%
#   2. EPOCHS: 50 → 35                → -30%
#   3. HyperbandPruner + prune ذكي    → -20%
#   4. رفض فوري للـ configs الفاشلة   → -15%
#   5. cudnn.benchmark = False         (تعلّمنا: True أبطأ مع AMP)
#   6. n_threads = 4
#   7. enqueue_trial أولي (4 seeds)
#   8. timeout = 20h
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

# ═══════════════════════════════════════════════════════════════════
# 🎯 إعدادات البحث (مسرَّعة)
# ═══════════════════════════════════════════════════════════════════
N_TRIALS            = 65
EPOCHS_PER_TRIAL    = 35           # ← كان 50
N_STARTUP_TRIALS    = 5            # ← كان 10
N_WARMUP_STEPS      = 5            # ← كان 6

SCALE               = 4
RGB_RANGE           = 1
SEED                = 42
EVAL_EVERY          = 1
MAX_ITERS_PER_EPOCH = None

DATA_DIR = r'D:\Mohamed Morsi\DATA'

STUDY_NAME   = "hutcn_hat_general_psnr_trainer"
STORAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "optuna_study_hat_general_psnr_trainer.db")
STORAGE_URL  = f"sqlite:///{STORAGE_PATH}"

TIMEOUT_SECONDS = 20 * 3600

# ─── CUDA tweaks ───
torch.backends.cudnn.benchmark = False      # ← تعلّمنا: True يبطئ مع AMP
try:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
except Exception:
    pass


# ===================================================================
# AMP helpers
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


def evaluate_psnr(model, val_loader, device):
    model.eval()
    psnr_sum, n = 0.0, 0
    with torch.no_grad():
        for lr_b, hr_b, _ in val_loader:
            lr_b, hr_b = lr_b.to(device), hr_b.to(device)
            sr = model(lr_b)
            sr = utility.quantize(sr, RGB_RANGE)
            psnr_sum += utility.calc_psnr(sr, hr_b, SCALE, RGB_RANGE,
                                          dataset=val_loader)
            n += 1
    return psnr_sum / max(n, 1)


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
# Objective
# ===================================================================
def objective(trial):
    # ---------- معاملات النموذج ----------
    nf = trial.suggest_int('n_feats', 64, 128, step=8)
    num_heads = trial.suggest_categorical('num_heads', [2, 4, 8, 16])
    if nf % num_heads != 0:
        raise optuna.TrialPruned()

    num_blocks = trial.suggest_int('num_blocks', 2, 4, step=1)
    window_size = trial.suggest_categorical('window_size', [8, 12, 16])
    patch_size = trial.suggest_categorical('patch_size', [128, 160, 192, 224])
    if window_size > patch_size:
        raise optuna.TrialPruned()

    # ═══════════════════════════════════════════════════════════════
    # ⚡ رفض فوري (< 1 ثانية) — قبل بناء النموذج
    # ═══════════════════════════════════════════════════════════════
    head_dim = nf // num_heads
    if head_dim < 12:
        print(f'   ⚡ [Trial {trial.number}] skip: head_dim={head_dim} (<12)')
        raise optuna.TrialPruned()
    if nf >= 112 and num_heads >= 16:
        print(f'   ⚡ [Trial {trial.number}] skip: nf={nf}+heads={num_heads} مزيج فاشل')
        raise optuna.TrialPruned()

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

    best_psnr, last_psnr = 0.0, 0.0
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
                avg_psnr = evaluate_psnr(model, val_loader, device)
                last_psnr = avg_psnr
                elapsed = (time.time() - trial_start) / 60.0
                print(f'   📈 [Trial {trial.number}] Epoch {epoch}/{EPOCHS}: '
                      f'PSNR = {avg_psnr:.3f} dB   ({elapsed:.1f} min)')

                trial.report(avg_psnr, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

                # ⚡ قطع ذكي متعدد المستويات
                try:
                    best_so_far = trial.study.best_value
                except ValueError:
                    best_so_far = 0.0
                if best_so_far > 0:
                    if epoch == 5 and avg_psnr < best_so_far - 1.5:
                        print(f'   ✂️ [Trial {trial.number}] prune@5: '
                              f'{avg_psnr:.3f} << {best_so_far:.3f} - 1.5')
                        raise optuna.TrialPruned()
                    if epoch == 10 and avg_psnr < best_so_far - 0.6:
                        print(f'   ✂️ [Trial {trial.number}] prune@10: '
                              f'{avg_psnr:.3f} < {best_so_far:.3f} - 0.6')
                        raise optuna.TrialPruned()
                    if epoch >= 15 and avg_psnr < best_so_far - 0.4:
                        print(f'   ✂️ [Trial {trial.number}] prune@{epoch}: '
                              f'{avg_psnr:.3f} < {best_so_far:.3f} - 0.4')
                        raise optuna.TrialPruned()

                best_psnr = max(best_psnr, avg_psnr)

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

    trial.set_user_attr('last_epoch_psnr', last_psnr)
    return best_psnr


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print(f"🔧 AMP: {'ON (' + str(AMP_DTYPE).split('.')[-1] + ')' if USE_AMP else 'OFF'}"
          f" | EPOCHS/trial: {EPOCHS_PER_TRIAL} | TIME-LIMIT: {TIMEOUT_SECONDS/3600:.0f}h")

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
    complete_trials = [t for t in study.trials if t.state == TS.COMPLETE]
    pruned_trials   = [t for t in study.trials if t.state == TS.PRUNED]
    failed_trials   = [t for t in study.trials if t.state == TS.FAIL]
    running_trials  = [t for t in study.trials if t.state == TS.RUNNING]
    remaining = max(0, N_TRIALS - len(complete_trials) - len(pruned_trials))

    print("=" * 70)
    print(f"📚 اسم الدراسة: {STUDY_NAME}")
    print(f"🎯 الهدف: {N_TRIALS} trial صالحة")
    print("=" * 70)
    print(f"   ✅ COMPLETE : {len(complete_trials)}")
    print(f"   ✂️ PRUNED   : {len(pruned_trials)}")
    print(f"   ❌ FAILED   : {len(failed_trials)}")
    print(f"   🔄 RUNNING  : {len(running_trials)}")
    print(f"   🎯 المتبقي  : {remaining}")
    if complete_trials:
        print(f"   🏆 أفضل PSNR: {study.best_value:.4f} dB (Trial #{study.best_trial.number})")
    print("=" * 70)

    # 🎯 توجيه TPE بـ 4 seeds معقولة (دراسة جديدة — لا تاريخ سابق)
    if len(complete_trials) == 0 and len(pruned_trials) == 0:
        seeds = [
            {'n_feats': 64, 'num_heads': 4, 'num_blocks': 2, 'window_size': 12,
             'patch_size': 128, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L2', 'lr': 3e-4, 'weight_decay': 1e-6},
            {'n_feats': 80, 'num_heads': 4, 'num_blocks': 3, 'window_size': 12,
             'patch_size': 160, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'Charbonnier', 'lr': 2.5e-4, 'weight_decay': 1e-5},
            {'n_feats': 96, 'num_heads': 8, 'num_blocks': 3, 'window_size': 12,
             'patch_size': 192, 'optimizer': 'AdamW', 'scheduler': 'cosine',
             'loss': 'L2', 'lr': 2e-4, 'weight_decay': 1e-5},
            {'n_feats': 72, 'num_heads': 4, 'num_blocks': 2, 'window_size': 8,
             'patch_size': 128, 'optimizer': 'ADAM', 'scheduler': 'step',
             'loss': 'L1', 'lr': 5e-4, 'weight_decay': 1e-6},
        ]
        for s in seeds:
            study.enqueue_trial(s)
        print(f"   🎯 تم توجيه TPE بـ {len(seeds)} seed أولية")

    if remaining <= 0:
        print("\n✅ تم إكمال جميع المحاولات المطلوبة.")
    else:
        print(f"\n🚀 بدء/استئناف البحث ({remaining} trial)...\n")
        try:
            # قبل study.optimize()، بعد الـ 4 seeds الحالية
            if len(complete_trials) < 5:  # فقط في البداية
                extra_seeds = [
                    # الجار المباشر لـ Trial 2 (Best) — lr أقل بقليل
                    {'n_feats': 96, 'num_heads': 8, 'num_blocks': 3, 'window_size': 12,
                    'patch_size': 192, 'optimizer': 'AdamW', 'scheduler': 'cosine',
                    'loss': 'L2', 'lr': 1.5e-4, 'weight_decay': 1e-5},
                    # نسخة بـ Charbonnier (يعمل جيداً في DAT)
                    {'n_feats': 96, 'num_heads': 8, 'num_blocks': 3, 'window_size': 12,
                    'patch_size': 192, 'optimizer': 'AdamW', 'scheduler': 'cosine',
                    'loss': 'Charbonnier', 'lr': 2.0e-4, 'weight_decay': 1e-5},
                    # نسخة أصغر + أعمق (blocks=4)
                    {'n_feats': 80, 'num_heads': 4, 'num_blocks': 4, 'window_size': 12,
                    'patch_size': 192, 'optimizer': 'AdamW', 'scheduler': 'cosine',
                    'loss': 'L2', 'lr': 2.5e-4, 'weight_decay': 1e-5},
                    # نفس بنية Trial 2 لكن heads=4 (head_dim=24)
                    {'n_feats': 96, 'num_heads': 4, 'num_blocks': 3, 'window_size': 12,
                    'patch_size': 192, 'optimizer': 'AdamW', 'scheduler': 'cosine',
                    'loss': 'L2', 'lr': 2.0e-4, 'weight_decay': 1e-5},
                ]
                for s in extra_seeds:
                    study.enqueue_trial(s)
            study.optimize(
                objective,
                n_trials=remaining,
                timeout=TIMEOUT_SECONDS,
                show_progress_bar=True,
                catch=(RuntimeError, MemoryError),
            )
        except KeyboardInterrupt:
            print("\n⚠️ تم الإيقاف يدوياً. النتائج محفوظة.")

    complete_now = [t for t in study.trials if t.state == TS.COMPLETE]
    if complete_now:
        print("\n" + "=" * 70)
        print("🏆 أفضل المعاملات النهائية:")
        print("=" * 70)
        for key, value in study.best_params.items():
            if isinstance(value, float):
                print(f"  {key:>18} : {value:.6e}")
            else:
                print(f"  {key:>18} : {value}")
        print(f"\n📈 أفضل PSNR: {study.best_value:.4f} dB")

        print("\n🔝 أفضل 5 trials:")
        for t in sorted(complete_now, key=lambda t: t.value, reverse=True)[:5]:
            print(f"   {t.value:.4f} dB | #{t.number} | nf={t.params['n_feats']} "
                  f"heads={t.params['num_heads']} blocks={t.params['num_blocks']} "
                  f"ws={t.params['window_size']} patch={t.params['patch_size']}")
        print("=" * 70)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_json = os.path.join(base_dir, 'best_params_hat_general_psnr_trainer.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump({
                'best_trial_number': study.best_trial.number,
                'best_psnr_db': study.best_value,
                'best_params': study.best_params,
                'amp_used': USE_AMP,
                'amp_dtype': str(AMP_DTYPE),
                'epochs_per_trial': EPOCHS_PER_TRIAL,
            }, f, indent=4, ensure_ascii=False)
        print(f"\n✅ محفوظ: {output_json}")

        try:
            csv_path = os.path.join(base_dir, 'optuna_trials_hat_general_psnr_trainer.csv')
            study.trials_dataframe().to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"✅ CSV: {csv_path}")
        except Exception as e:
            print(f"⚠️ CSV: {e}")