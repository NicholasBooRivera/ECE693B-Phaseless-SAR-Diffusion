# Native equations for the deck

Each equation box on the slides has a small grey "Eq. n" tag in its lower-right corner. Replace each box's plain text with the matching native equation below.

## How to insert one

1. Click the slide, then press **Alt + =**, or go to **Insert → Equation**. An empty equation box appears and the **Equation** tab opens.
2. On the Equation tab, pick the input format: **Unicode** (recommended) or **LaTeX**.
3. Paste one line from below, either the UnicodeMath line or the LaTeX line, matching the format you picked.
4. Press **Ctrl + =**, or choose **Convert → Current – Professional**, to typeset it.
5. Set the font size (about 18 pt for single equations, 14–16 pt inside cards), move it into the box, and delete the old plain text. Keep or delete the "Eq. n" tag as you like.

Notes:
- Use the **UnicodeMath** line if a LaTeX command doesn't convert. UnicodeMath is PowerPoint's own format and always converts. Office supports only part of LaTeX, and `\mathbb`, `\mathcal` and `\varnothing` may not convert on older Office versions.
- In UnicodeMath, text in double quotes ("rad", "per scene") stays upright, as words.
- After typing a UnicodeMath line you can also press **space** or **Enter** to build it.

---

## Slide 3: SAR needs phase coherence

**Eq. 1: back-projection**
- UnicodeMath: `I(𝐩)=∑_(k=1)^61 w_k s_k (R_k (𝐩)) e^(j 4π f_c R_k (𝐩)/c)`
- LaTeX: `I(\mathbf{p})=\sum_{k=1}^{61} w_k\, s_k\left(R_k(\mathbf{p})\right) e^{j4\pi f_c R_k(\mathbf{p})/c}`

**Eq. 2: phase error from a 2 cm position error**
- UnicodeMath: `Δφ=(4π Δr)/λ≈3.6 "rad"`
- LaTeX: `\Delta\phi=\frac{4\pi\,\Delta r}{\lambda}\approx 3.6\ \mathrm{rad}`

## Slide 11: how phase retrieval works

**Eq. 3: phaseless measurement**
- UnicodeMath: `y=|A x|+e`
- LaTeX: `y=\left|A x\right|+e`

**Eq. 4: range resolution**
- UnicodeMath: `δ_r=c/2B≈25 "cm"`
- LaTeX: `\delta_r=\frac{c}{2B}\approx 25\ \mathrm{cm}`

**Eq. 5: cross-range resolution with phase**
- UnicodeMath: `δ_x≈λρ/2L≈10 "cm"`
- LaTeX: `\delta_x\approx\frac{\lambda\rho}{2L}\approx 10\ \mathrm{cm}`

**Eq. 6: cross-range information without phase**
- UnicodeMath: `ΔR≈Lx/ρ  ⇒  δ_x≈(ρ δ_r)/L≈70 "cm"`
- LaTeX: `\Delta R\approx\frac{Lx}{\rho}\ \Rightarrow\ \delta_x\approx\frac{\rho\,\delta_r}{L}\approx 70\ \mathrm{cm}`

## Slide 12: delay-aligned envelope stack

**Eq. 7: distance from rail stop k to a pixel**
- UnicodeMath: `R_k (x,y)=√((x-u_k )^2+y^2+h^2 )`
- LaTeX: `R_k(x,y)=\sqrt{(x-u_k)^2+y^2+h^2}`

**Eq. 8: aligned stack, where E_k is rail stop k's envelope**
- UnicodeMath: `Y_k (x,y)=E_k (R_k (x,y))`
- LaTeX: `Y_k(x,y)=E_k\left(R_k(x,y)\right)`

## Slide 13: regression vs. diffusion

**Eq. 9: regression loss and what it learns**
- UnicodeMath: `min┬f 𝔼‖f(Y)-x‖^2  ⇒  f(Y)≈𝔼[x|y]`
- LaTeX: `\min_f\ \mathbb{E}\left\|f(Y)-x\right\|^2\ \Rightarrow\ f(Y)\approx\mathbb{E}[x\mid y]`

**Eq. 10: forward noising**
- UnicodeMath: `x_t=√(α̅_t ) x+√(1-α̅_t ) ϵ,  ϵ∼N(0,I)`
- LaTeX: `x_t=\sqrt{\bar\alpha_t}\,x+\sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal{N}(0,I)`

**Eq. 11: diffusion training loss**
- UnicodeMath: `min┬θ 𝔼‖ϵ-ϵ_θ (x_t,t,Y)‖^2`
- LaTeX: `\min_\theta\ \mathbb{E}\left\|\epsilon-\epsilon_\theta(x_t,t,Y)\right\|^2`

**Eq. 12: mean of K samples**
- UnicodeMath: `x̅=1/K ∑_(i=1)^K x^((i) )≈𝔼[x|y],  K=32`
- LaTeX: `\bar{x}=\frac{1}{K}\sum_{i=1}^{K}x^{(i)}\approx\mathbb{E}[x\mid y],\quad K=32`

## Slide 15: variants

**Eq. 13: v-prediction target**
- UnicodeMath: `v=√(α̅_t ) ϵ-√(1-α̅_t ) x`
- LaTeX: `v=\sqrt{\bar\alpha_t}\,\epsilon-\sqrt{1-\bar\alpha_t}\,x`

**Eq. 14: classifier-free guidance**
- UnicodeMath: `ϵ̃=(1+w) ϵ_θ (x_t,t,Y)-w ϵ_θ (x_t,t,∅)`
- LaTeX: `\tilde\epsilon=(1+w)\,\epsilon_\theta(x_t,t,Y)-w\,\epsilon_\theta(x_t,t,\varnothing)`

**Eq. 15: residual diffusion**
- UnicodeMath: `x=f(Y)+r`
- LaTeX: `x=f(Y)+r`

**Eq. 16: InDI bridge step**
- UnicodeMath: `x_(t-δ)=δ/t x̂_0+(1-δ/t) x_t`
- LaTeX: `x_{t-\delta}=\frac{\delta}{t}\,\hat{x}_0+\left(1-\frac{\delta}{t}\right)x_t`

**Eq. 17: DPS data-consistency step**
- UnicodeMath: `x_(t-1)←x_(t-1)-ζ ∇_(x_t ) ‖y-|A x̂_0 (x_t )|‖^2`
- LaTeX: `x_{t-1}\leftarrow x_{t-1}-\zeta\,\nabla_{x_t}\left\|y-\left|A\,\hat{x}_0(x_t)\right|\right\|^2`

## Slide 17: how we score

**Eq. 18: signal-to-clutter ratio**
- UnicodeMath: `"SCR"=10 log_10⁡(P_"target"/P_"clutter" )`
- LaTeX: `\mathrm{SCR}=10\log_{10}\frac{P_{\mathrm{target}}}{P_{\mathrm{clutter}}}`

**Eq. 19: equal false-alarm threshold for method m**
- UnicodeMath: `τ_m:  "FA"_m (τ_m )=0.5 " per scene"`
- LaTeX: `\tau_m:\ \mathrm{FA}_m(\tau_m)=0.5\ \text{per scene}`
