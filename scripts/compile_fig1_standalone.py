import subprocess
import os
import fitz

standalone_tex = r'''\documentclass[tikz, border=4pt]{standalone}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,fit,calc}
\usepackage{xcolor}

\definecolor{cblue}{RGB}{37, 99, 235}
\definecolor{cbluebg}{RGB}{245, 248, 255}
\definecolor{cteal}{RGB}{13, 148, 136}
\definecolor{ctealbg}{RGB}{240, 253, 250}
\definecolor{cpurple}{RGB}{109, 40, 217}
\definecolor{cpurplebg}{RGB}{248, 245, 255}
\definecolor{cgreen}{RGB}{22, 163, 74}
\definecolor{cgreenbg}{RGB}{240, 253, 244}
\definecolor{camber}{RGB}{217, 119, 6}
\definecolor{camberbg}{RGB}{254, 243, 199}
\definecolor{cred}{RGB}{220, 38, 38}
\definecolor{credbg}{RGB}{254, 242, 242}
\definecolor{cslate}{RGB}{100, 116, 139}

\begin{document}

\begin{tikzpicture}[
    x=1.0cm, y=1.0cm,
    >=Stealth,
    container/.style={
        draw=#1!70!black,
        fill=white,
        line width=0.8pt,
        rounded corners=4pt
    },
    coltag/.style={
        draw=#1!70!black,
        fill=#1!10,
        line width=0.6pt,
        rounded corners=3pt,
        font=\sffamily\bfseries\small,
        text=#1!90!black,
        inner sep=3.5pt
    },
    block/.style={
        draw=#1!75!black,
        fill=#1!5,
        line width=0.7pt,
        rounded corners=3pt,
        align=center,
        inner sep=4.5pt
    },
    tensor/.style={
        draw=#1!80!black,
        fill=#1!12,
        line width=0.7pt,
        rounded corners=2pt,
        align=center,
        font=\sffamily\bfseries\small,
        inner sep=3.5pt
    },
    op/.style={
        draw=#1!90!black,
        fill=#1!18,
        circle,
        line width=0.85pt,
        align=center,
        font=\bfseries\normalsize,
        inner sep=2pt
    },
    arrow/.style={
        -{Stealth[length=2.0mm,width=1.4mm]},
        line width=0.85pt,
        draw=#1!85!black
    },
    dasharrow/.style={
        -{Stealth[length=2.0mm,width=1.4mm]},
        line width=0.85pt,
        dashed,
        draw=#1!85!black
    }
]

% ==============================================================================
% 1. LATENT ENCODING (X: 0.0 to 5.5, Y: 0.55 to 9.55)
% ==============================================================================
\draw[container=cblue] (0.0, 0.55) rectangle (5.5, 9.55);
\node[coltag=cblue, anchor=north] at (2.75, 9.42) {1. Latent Encoding};

% Workload Spec & Encoder
\node[tensor=cblue] (win) at (2.75, 8.45) {
    \parbox{4.7cm}{\centering Workload Spec: $x = (m, s)$}
};

\node[block=cblue] (wenc) at (2.75, 7.25) {
    \parbox{4.7cm}{\centering Workload Encoder $E_W$}
};
\draw[arrow=cblue] (win) -- (wenc);

\node[tensor=cblue, fill=cblue!20] (wlat) at (2.75, 6.05) {
    \parbox{4.4cm}{\centering Workload Latent $w_x \in \mathbb{R}^d$}
};
\draw[arrow=cblue] (wenc) -- (wlat);

% Zero-Leakage Blinding
\node[draw=cred!80, fill=credbg, dashed, line width=0.6pt, rounded corners=2pt, inner sep=4pt] (blind) at (2.75, 4.95) {
    \parbox{4.7cm}{\centering \textcolor{cred!90!black}{\textbf{\footnotesize Zero-Leakage Blinding: $[y_{\text{eval}} \leftarrow \mathrm{NaN}]$}}}
};

% Hardware Latent & Encoder
\node[tensor=cteal, fill=cteal!20] (hlat) at (2.75, 3.85) {
    \parbox{4.4cm}{\centering Hardware Latent $h_g \in \mathbb{R}^d$}
};

\node[block=cteal] (henc) at (2.75, 2.65) {
    \parbox{4.7cm}{\centering Hardware Encoder $E_H$}
};
\draw[arrow=cteal] (henc) -- (hlat);

\node[tensor=cteal] (hin) at (2.75, 1.45) {
    \parbox{4.7cm}{\centering Hardware Spec: $g \in \mathcal{G}$}
};
\draw[arrow=cteal] (hin) -- (henc);

% ==============================================================================
% 2. DECOUPLED FUSION & OPTIONAL FiLM (X: 6.1 to 12.3, Y: 0.55 to 9.55)
% ==============================================================================
\draw[container=cpurple] (6.1, 0.55) rectangle (12.3, 9.55);
\node[coltag=cpurple, anchor=north] at (9.2, 9.42) {2. Decoupled Fusion \& FiLM};

% Bipartite Cross-Attention Block (Qualified for L_k = 1)
\node[block=cpurple, fill=cpurplebg, anchor=north] (attn) at (9.2, 8.7) {
    \parbox{5.7cm}{\centering \textbf{\small Bipartite Cross-Attention}\\[0.15em]
    \footnotesize $Q = W_q w_x,\; K = W_k h_g,\; V = W_v h_g$\\[0.12em]
    \scriptsize Pairwise $L_k{=}1$: $\mathrm{softmax}{=}1.0$ (decoupled linear fusion)}
};

% Clean Orthogonal Routing in Inter-Panel Gap (X = 5.72 / 5.92)
\draw[arrow=cblue] (wlat.east) -- (5.72, 6.05) |- (attn.172);
\draw[arrow=cteal] (hlat.east) -- (5.92, 3.85) |- (attn.192);

% Residual Addition & LayerNorm (Aligned with wlat at Y=6.05)
\node[op=cblue] (add1) at (9.2, 6.05) {$\bigoplus$};
\node[font=\bfseries\scriptsize, cblue, anchor=west] at (9.55, 6.05) {Residual LN};
\draw[arrow=cpurple] (attn.south) -- (add1.north);
\draw[arrow=cblue] (5.72, 6.05) -- (add1.west);

% Feed-Forward Network
\node[block=cpurple, below=0.35cm of add1] (ffn) {
    \parbox{5.7cm}{\centering \textbf{\small Feed-Forward Network (FFN)}\\[0.12em]
    \footnotesize Dense Projection \& LayerNorm $\to z$}
};
\draw[arrow=cblue] (add1.south) -- (ffn.north);

% FiLM Modulation Block
\node[block=camber, fill=camberbg, below=0.4cm of ffn] (film) {
    \parbox{5.7cm}{\centering \textbf{\small FiLM Latent Adapter (Optional)}\\[0.12em]
    \footnotesize $z^* = \gamma_k \odot z + \beta_k$\\[0.12em]
    \scriptsize Zero-Shot: $[\mathbf{1}, \mathbf{0}] \;\mid\;$ Probed ($k{\le}5$): $[\gamma_k, \beta_k]$}
};
\draw[arrow=cpurple] (ffn.south) -- (film.north);

% Conditioned Representation Tensor
\node[tensor=camber, fill=camber!25, below=0.45cm of film] (zfilm) {
    \parbox{5.0cm}{\centering Conditioned Latent: $z^* \in \mathbb{R}^d$}
};
\draw[arrow=camber] (film.south) -- (zfilm.north);

% ==============================================================================
% 3. 5-SEED ENSEMBLE & PHYSICS RECOMBINATION (X: 12.8 to 19.3, Y: 0.55 to 9.55)
% ==============================================================================
\draw[container=cteal] (12.8, 0.55) rectangle (19.3, 9.55);
\node[coltag=cteal, anchor=north] at (16.05, 9.42) {3. 5-Seed Physics Recombination};

% Path B: 5-Seed Neural Latent Heads (Left)
\node[block=cteal, anchor=north] (heads) at (14.4, 8.7) {
    \parbox{2.8cm}{\centering \textbf{\small Path B: Neural}\\[0.18em]
    \footnotesize 5-Seed Heads ($M{=}5$)\\[0.15em]
    \scriptsize Latency $r_\theta^{(m)}$\\[0.1em]
    \scriptsize Power $p_\theta^{(m)}$\\[0.1em]
    \scriptsize Log-Var $s_\theta^{(m)}$}
};
\draw[arrow=camber] (zfilm.east) -| ++(0.25, 0) |- (heads.west);

% Path A: Roofline Analytical Floor (Right)
\node[block=cteal, fill=ctealbg, anchor=north] (roof) at (17.7, 8.7) {
    \parbox{2.8cm}{\centering \textbf{\small Path A: Physics}\\[0.18em]
    \footnotesize Analytical Floor\\[0.15em]
    \scriptsize Roofline $T_{\text{roof}}$\\[0.1em]
    \scriptsize Thermal $\mathrm{TDP}$\\[0.1em]
    \scriptsize Bandwidth $B_{\text{mem}}$}
};

% Multiplicative Floor Operator
\node[op=cteal, font=\bfseries\normalsize] (mult) at (16.05, 6.05) {$\bigotimes$};
\draw[arrow=cteal] (heads.south) |- (mult.west);
\draw[arrow=cteal] (roof.south) |- (mult.east);

% Physically Bounded Predictions Card
\node[block=cgreen, fill=cgreenbg, below=0.45cm of mult] (preds) {
    \parbox{5.9cm}{
        \centering
        \textbf{\small 5-Seed Bounded Predictions \& Std}\\[0.3em]
        \footnotesize $\hat{T} = T_{\text{roof}} \cdot \exp\!\left(\bar{r}_\theta\right) \ge T_{\text{roof}}$\\[0.3em]
        $\hat{P} = \mathrm{TDP} \cdot \frac{1}{M}\sum_{m=1}^M \sigma\!\left(p_\theta^{(m)}\right) \le \mathrm{TDP}$\\[0.3em]
        $\hat{\sigma}_{\text{total}} = \hat{T}\sqrt{\bar{v}_{\text{ale}} + \mathrm{Var}_m\!\left(\tilde{r}_\theta^{(m)}\right)}$
    }
};
\draw[arrow=cteal] (mult.south) -- (preds.north);

% ==============================================================================
% 4. RISK CALIBRATION & POWER-MINIMAL SELECTION (X: 19.8 to 26.3, Y: 0.55 to 9.55)
% ==============================================================================
\draw[container=cgreen] (19.8, 0.55) rectangle (26.3, 9.55);
\node[coltag=cgreen, anchor=north] at (23.05, 9.42) {4. Risk Calibration \& Selection};

% Covariate Shift Metric
\node[block=cpurple, fill=cpurplebg, anchor=north] (maha) at (23.05, 8.7) {
    \parbox{5.8cm}{\centering \textbf{\small Covariate Shift Estimator}\\[0.12em]
    \footnotesize Mahalanobis Distance: $d_{\text{shift}}(g, \mathcal{D}_{\text{train}})$}
};

% Conformal Bound (Clean relative placement, single-line subtitle)
\node[block=cpurple, fill=cpurplebg, below=0.35cm of maha] (conf) {
    \parbox{5.8cm}{\centering \textbf{\small Shift-Scaled Mean-ITL Bound}\\[0.15em]
    \footnotesize $\hat{T}_{\text{upper}} = \hat{T} + \hat{q}_{\text{shift}}(g) \cdot \hat{\sigma}_{\text{total}}$\\[0.12em]
    \scriptsize Empirical Mean-ITL Bound (non-exchangeable)}
};
\draw[arrow=cpurple] (maha.south) -- (conf.north);
\draw[arrow=cteal] (preds.east) -| ++(0.22, 0) |- (conf.west);

% Feasible Set & Optimization (Clean relative placement)
\node[block=cgreen, fill=cgreenbg, below=0.38cm of conf] (sel) {
    \parbox{5.8cm}{
        \centering
        \textbf{\small SLA-Constrained Power Minimization}\\[0.15em]
        \footnotesize $g^* = \arg\min_{g \in \mathcal{G}_{\text{feas}}} \hat{P}(x, g)$\\[0.12em]
        \scriptsize $\mathcal{G}_{\text{feas}} = \{g \in \mathcal{G} : \hat{T}_{\text{upper}}(x, g) \le T_{\max}\}$
    }
};
\draw[arrow=cpurple] (conf.south) -- (sel.north);

% Optimal Dispatch Output Node
\node[tensor=cgreen, fill=cgreen!30, line width=1.0pt, below=0.35cm of sel] (out) {
    \parbox{5.4cm}{\centering \footnotesize \textbf{Output: Selected GPU $g^*$ or Abstain ($\emptyset$)}}
};
\draw[arrow=cgreen, line width=1.2pt] (sel.south) -- (out.north);

% Optional Few-Shot Calibration Probing Audit
\node[block=camber, fill=camberbg, dashed, below=0.35cm of out] (roaa) {
    \parbox{5.8cm}{\centering \textbf{\footnotesize Optional Calibration Probing ($k{\in}\{1..5\}$)}\\[0.1em]
    \scriptsize Audited: Uniform Random, Diversity, Uncertainty, ROAA}
};

% ==============================================================================
% BOTTOM OPTIONAL PROBING LOOP
% ==============================================================================
\draw[dasharrow=camber] (roaa.west) -- ++(-0.32, 0) |- (16.05, 0.16) -- (6.35, 0.16) |- (film.west);
\node[fill=camberbg, draw=camber, dashed, rounded corners=2pt, font=\sffamily\bfseries\scriptsize, text=camber!90!black, inner sep=2.5pt] 
    at (16.05, 0.16) {Optional Few-Shot Loop ($k>0$): Updates FiLM $[\gamma_k, \beta_k]$ (Zero-Shot $k=0$ Default)};

\end{tikzpicture}

\end{document}
'''

with open('paper/figures/fig1_architecture.tex', 'w') as f:
    f.write(standalone_tex)

res = subprocess.run(['tectonic', 'paper/figures/fig1_architecture.tex'], capture_output=True, text=True)
print("Returncode:", res.returncode)
if res.returncode == 0:
    doc = fitz.open('paper/figures/fig1_architecture.pdf')
    page = doc[0]
    pix = page.get_pixmap(dpi=300)
    pix.save('paper/figures/fig1_architecture.png')
    pix.save('experiments/figures/fig1_architecture.png')
    print("Saved fig1_architecture.pdf and png (300 DPI):", pix.width, pix.height)
else:
    print(res.stdout)
    print(res.stderr)
