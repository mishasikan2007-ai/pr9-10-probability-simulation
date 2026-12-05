import random
import math

try:
    import numpy as np
    import matplotlib.pyplot as plt
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
  
random.seed(13)

def stats(data):
    n = len(data)
    m = sum(data) / n
    diffs = [x - m for x in data]
    m2 = sum(d * d for d in diffs) / n
    m3 = sum(d * d * d for d in diffs) / n
    m4 = sum(d * d * d * d for d in diffs) / n
    std = math.sqrt(m2)
    skew = m3 / (std ** 3)
    kurt = m4 / (m2 ** 2) - 3.0
    return m, m2, std, skew, kurt

def percentile(sorted_data, p):
    n = len(sorted_data)
    idx = (p / 100.0) * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_data[lo]
    return sorted_data[lo] + (idx - lo) * (sorted_data[hi] - sorted_data[lo])

def block1():
    print("=== БЛОК 1: Перевірка ЦГТ ===")
    N = 100000
    k_values = [1, 2, 5, 12, 30]
    z_dict = {}

    for k in k_values:
        mu_s = 0.5 * k
        sigma_s = math.sqrt(k / 12.0)
        z_vals = [(sum(random.random() for _ in range(k)) - mu_s) / sigma_s for _ in range(N)]
        z_dict[k] = z_vals
        m, v, _, sk, ku = stats(z_vals)
        print(f"k={k:<2} | M={m:+.4f} | D={v:.4f} | Skew={sk:+.4f} | Kurt={ku:+.4f}")

    if HAS_PLOT:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        axes = axes.flatten()
        z_grid = np.linspace(-4, 4, 400)
        norm_pdf = (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z_grid ** 2)
        for idx, k in enumerate(k_values):
            ax = axes[idx]
            ax.hist(z_dict[k], bins=60, density=True, alpha=0.65, edgecolor='white', linewidth=0.4, label='Гістограма $Z_k$')
            ax.plot(z_grid, norm_pdf, 'r-', linewidth=2, label='$\\varphi(z)$ N(0,1)')
            ax.set_title(f'k = {k}')
            ax.set_xlim(-4, 4)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axes[5].axis('off')
        fig.suptitle('Блок 1. Перевірка ЦГТ (N = 100 000)')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig('block1_clt.png', dpi=150)
        plt.close(fig)

def block2():
    print("\n=== БЛОК 2 (Варіант 2: MTBF сервера, Exp(0.05)) ===")
    N = 100000
    lam = 0.05
    x = [random.expovariate(lam) for _ in range(N)]
    m, v, s, _, _ = stats(x)
    p_gt30 = sum(1 for val in x if val > 30.0) / N
    p_exact = math.exp(-lam * 30.0)
    print(f"M={m:.4f} (теор 20.0000) | D={v:.4f} (теор 400.0000) | sigma={s:.4f} (теор 20.0000)")
    print(f"P(X>30)={p_gt30:.4f} (теор {p_exact:.4f}, похибка={abs(p_gt30 - p_exact):.4f})")

    if HAS_PLOT:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        x_grid = np.linspace(0, 120, 400)
        ax.hist([v for v in x if v <= 120], bins=60, range=(0, 120), density=True, alpha=0.65, edgecolor='white', linewidth=0.4, label='Емпірична щільність')
        ax.plot(x_grid, lam * np.exp(-lam * x_grid), 'r-', linewidth=2, label='Теоретична $f(x)=0.05e^{-0.05x}$')
        ax.axvline(30, color='black', linestyle='--', linewidth=1.5, label='x = 30 год')
        ax.set_title('Блок 2. Щільність розподілу MTBF сервера: Exp(0.05)')
        ax.set_xlabel('x, год')
        ax.set_ylabel('f(x)')
        ax.set_xlim(0, 120)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig('block2_mtbf_exp.png', dpi=150)
        plt.close(fig)

def block3():
    print("\n=== БЛОК 3: Перцентильний аналіз затримок ===")
    N = 100000
    lat = [random.gauss(20.0, 4.0) if random.random() < 0.90 else random.expovariate(0.01) for _ in range(N)]
    m, _, s, _, _ = stats(lat)
    lat_sorted = sorted(lat)
    p50 = percentile(lat_sorted, 50)
    p90 = percentile(lat_sorted, 90)
    p95 = percentile(lat_sorted, 95)
    p99 = percentile(lat_sorted, 99)
    print(f"M={m:.4f} | sigma={s:.4f} | p50={p50:.4f} | p90={p90:.4f} | p95={p95:.4f} | p99={p99:.4f}")

    if HAS_PLOT:
        lat_arr = np.array(lat_sorted)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        ax1.hist(lat_arr[lat_arr <= 300], bins=80, range=(0, 300), density=True, alpha=0.65, edgecolor='white', linewidth=0.3)
        ecdf_y = np.arange(1, N + 1) / N
        mask = lat_arr <= 300
        ax2.plot(lat_arr[mask][::50], ecdf_y[mask][::50], linewidth=2, label='F(x)')
        for val, lbl, col in [(p50, f'p50={p50:.1f}', 'green'), (p90, f'p90={p90:.1f}', 'orange'), (p95, f'p95={p95:.1f}', 'purple'), (p99, f'p99={p99:.1f}', 'red')]:
            ax1.axvline(val, color=col, linestyle='--', linewidth=1.5, label=lbl)
            ax2.axvline(val, color=col, linestyle='--', linewidth=1.5, label=lbl)
        ax1.set_title('Гістограма щільності (0..300 мс)')
        ax2.set_title('Функція розподілу F(x)')
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)
        ax2.legend(fontsize=8, loc='lower right')
        plt.tight_layout()
        plt.savefig('block3_latency.png', dpi=150)
        plt.close(fig)

def block4():
    print("\n=== БЛОК 4 (Варіант 5: Смуга CDN, правило 3 sigma) ===")
    N = 100000
    x = [random.gauss(50.0, 10.0) for _ in range(N)]
    m, _, s, _, _ = stats(x)
    p_3s = sum(1 for val in x if 20.0 <= val <= 80.0) / N
    p_exact = math.erf(3.0 / math.sqrt(2.0))
    print(f"M={m:.4f} | sigma={s:.4f} | P(20<=X<=80)={p_3s:.5f} (теор {p_exact:.5f}, похибка={abs(p_3s - p_exact):.5f})")

if __name__ == "__main__":
    block1()
    block2()
    block3()
    block4()
