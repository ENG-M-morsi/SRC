# ===================================================================
# hyperopt_general_ssim.py
# بحث شامل (HAT) — الهدف: أعلى SSIM
# SSIM هنا يُحسب بنفس طريقة المشروع الأصلي (Trainer في وضع test_only):
#   utility.quantize  ثم  utility.calc_ssim
#   (الصورة كاملة | قناة Y | border = ceil(scale) | نافذة Gaussian 11×11, σ=1.5)
# ويُسجَّل PSNR (بنفس طريقة Trainer) كمعلومة مرافقة لكل trial.
# متوافق مع: dhtcun.py / dhtcu_block.py / custom_attention_blocks.py (نسخة HAT العامة)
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
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import utility
import data
from option import args as base_args
from model.dhtcun import HUTCN
from model import dhtcu_block as B
from model.custom_attention_blocks import HAT

# ═══════════════════════════════════════════════════════════════════
# 🎯 إعدادات البحث
# ═══════════════════════════════════════════════════════════════════
N_TRIALS = 50
EPOCHS_PER_TRIAL = 50
N_STARTUP_TRIALS = 10
N_WARMUP_STEPS = 6

SCALE = 4
RGB_RANGE = 1                 # يطابق --rgb_range 1 في أمر التدريب
SEED = 42
# حساب SSIM بطيء نسبياً (scipy على صور 2K): نحو 3 ثوانٍ للصورة الواحدة
# في اختبار على جهازي (قد يختلف جهازك). لذلك يُقيَّم كل N epoch فقط.
EVAL_EVERY = 5                # 1 = كل epoch (أدق وأبطأ)
MAX_ITERS_PER_EPOCH = None    # None = epoch كامل كما في الأصل. مثال: 250 لتسريع البحث

DATA_DIR = r'D:\Mohamed Morsi\DATA'

# ⚠️ دراسة وقاعدة بيانات جديدتان: الهدف (SSIM) يختلف عن أي دراسة سابقة (PSNR)
STUDY_NAME = "hutcn_hat_general_ssim"
STORAGE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "optuna_study_hat_general_ssim.db")
STORAGE_URL = f"sqlite:///{STORAGE_PATH}"


# ===================================================================
# دوال الخسارة الإضافية
# ===================================================================
class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        return torch.mean(torch.sqrt((x - y) ** 2 + self.eps ** 2))


class HuberLoss(nn.Module):
    def __init__(self, delta=0.01):
        super(HuberLoss, self).__init__()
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
    """نفس منطق Trainer.test: quantize ثم utility.calc_psnr و utility.calc_ssim."""
    model.eval()
    psnr_sum, ssim_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for lr_b, hr_b, _ in val_loader:
            lr_b, hr_b = lr_b.to(device), hr_b.to(device)
            sr = model(lr_b)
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
    args.n_threads = 0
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
    window_size = trial.suggest_categorical('window_size', [8, 12, 16])

    patch_size = trial.suggest_categorical('patch_size', [128, 160, 192, 224, 256])
    if window_size > patch_size:
        raise optuna.TrialPruned()

    # ---------- معاملات التدريب ----------
    optimizer_name = trial.suggest_categorical('optimizer', ['ADAM', 'AdamW'])
    scheduler_name = trial.suggest_categorical('scheduler', ['fixed', 'cosine', 'step'])
    loss_name = trial.suggest_categorical('loss', ['L1', 'L2', 'Charbonnier', 'Huber'])
    lr = trial.suggest_float('lr', 1e-5, 5e-4, log=True)
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)

    set_seed(SEED)   # نفس التهيئة وترتيب البيانات لكل trial => مقارنة أعدل

    # ---------- بناء النموذج ----------
    # HUTCN في مشروع HAT لا يستقبل num_heads/window_size/num_blocks،
    # لذا نعيد تعريف HAT داخل كل TCN (نفس أسلوب سكربت HAT الأصلي)
    model = HUTCN(in_nc=3, nf=nf, num_modules=1, out_nc=3, upscale=SCALE)
    for module in model.modules():
        if isinstance(module, B.TCN):
            module.hat = HAT(
                dim=nf,
                num_heads=num_heads,
                window_size=window_size,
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

    # ---------- تحميل البيانات ----------
    trial_params = {'patch_size': patch_size, 'batch_size': 8}
    train_loader, test_loaders = get_loaders_from_args(trial_params, base_args)
    val_loader = test_loaders[0] if test_loaders else None
    if val_loader is None:
        raise optuna.TrialPruned()

    n_params = sum(p.numel() for p in model.parameters())
    print(f'   📊 [Trial {trial.number}] nf={nf}, heads={num_heads}, '
          f'blocks={num_blocks}, ws={window_size}, patch={patch_size}, '
          f'opt={optimizer_name}, sched={scheduler_name}, loss={loss_name}, '
          f'lr={lr:.2e}, params={n_params:,}')

    # ---------- حلقة التدريب ----------
    best_ssim, psnr_at_best, last_ssim, last_psnr = 0.0, 0.0, 0.0, 0.0
    try:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            for it, (lr_b, hr_b, _) in enumerate(train_loader):
                if MAX_ITERS_PER_EPOCH and it >= MAX_ITERS_PER_EPOCH:
                    break
                lr_b, hr_b = lr_b.to(device), hr_b.to(device)
                optimizer.zero_grad()
                sr = model(lr_b)
                loss = criterion(sr, hr_b)
                loss.backward()
                optimizer.step()

            if scheduler is not None:
                scheduler.step()

            if epoch % EVAL_EVERY == 0 or epoch == EPOCHS:
                avg_psnr, avg_ssim = evaluate_psnr_ssim(model, val_loader, device)
                last_psnr, last_ssim = avg_psnr, avg_ssim
                print(f'   📈 [Trial {trial.number}] Epoch {epoch}/{EPOCHS}: '
                      f'SSIM = {avg_ssim:.4f} | PSNR = {avg_psnr:.3f} dB')

                trial.report(avg_ssim, epoch)
                if trial.should_prune():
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

    trial.set_user_attr('psnr_at_best_ssim', psnr_at_best)
    trial.set_user_attr('last_epoch_ssim', last_ssim)
    trial.set_user_attr('last_epoch_psnr', last_psnr)
    return best_ssim


# ===================================================================
# تشغيل البحث
# ===================================================================
if __name__ == "__main__":
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE_URL,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=N_STARTUP_TRIALS,
            n_warmup_steps=N_WARMUP_STEPS,
        ),
        load_if_exists=True
    )

    TS = optuna.trial.TrialState
    complete_trials = [t for t in study.trials if t.state == TS.COMPLETE]
    pruned_trials = [t for t in study.trials if t.state == TS.PRUNED]
    failed_trials = [t for t in study.trials if t.state == TS.FAIL]
    running_trials = [t for t in study.trials if t.state == TS.RUNNING]
    # الـ FAIL و RUNNING (المتوقفة) لا تستهلك من ميزانية البحث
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
        print("   💡 لبدء بحث جديد: غيّر STUDY_NAME و STORAGE_PATH")
    else:
        print(f"\n🚀 بدء/استئناف البحث ({remaining} trial)...\n")
        try:
            study.optimize(
                objective,
                n_trials=remaining,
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
        output_json = os.path.join(base_dir, 'best_params_hat_general_ssim.json')
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump({
                'best_trial_number': study.best_trial.number,
                'best_ssim': study.best_value,
                'psnr_at_best_ssim_db': best_psnr_attr,
                'best_params': study.best_params,
            }, f, indent=4, ensure_ascii=False)
        print(f"\n✅ محفوظ في: {output_json}")

        try:
            csv_path = os.path.join(base_dir, 'optuna_trials_hat_general_ssim.csv')
            study.trials_dataframe().to_csv(csv_path, index=False,
                                            encoding='utf-8-sig')
            print(f"✅ CSV: {csv_path}")
        except Exception as e:
            print(f"⚠️ تعذّر حفظ CSV: {e}")
