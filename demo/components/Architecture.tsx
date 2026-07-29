const CARDS = [
  {
    roman: "I",
    title: "Hand-coded estimation",
    body: "Constrained MLE via unconstrained reparameterization — no off-the-shelf fit(). Bollerslev-Wooldridge robust standard errors by default, delta-method through the transform, with Hessian-conditioning and constraint-boundary guards.",
  },
  {
    roman: "II",
    title: "Numba recursions",
    body: "GARCH, GJR and EGARCH variance recursions compiled with @njit. A model is a thin spec — recursion, parameter names, transform family — over shared estimation machinery.",
  },
  {
    roman: "III",
    title: "Hansen skewed-t tails",
    body: "Daily equity returns are negatively skewed (standardized-residual skew ≈ −0.66). The Hansen (1994) skewed-t innovation is what closes the 1% tail — and what separates the passing model from the failing ones below.",
  },
  {
    roman: "IV",
    title: "arch as oracle, never a crutch",
    body: "The arch library never appears in library code. It lives only in the test suite, where every estimator must reproduce its parameters to ≤1e-3.",
  },
];

export function Architecture() {
  return (
    <section className="border-y border-hairline bg-paper">
      <div className="mx-auto max-w-5xl px-6 py-14 sm:py-16">
        <h2 className="font-display text-3xl font-semibold text-ink sm:text-4xl">
          From scratch, checked against an oracle
        </h2>
        <div className="mt-8 grid gap-px border border-hairline bg-hairline sm:grid-cols-2">
          {CARDS.map((c) => (
            <article key={c.roman} className="bg-panel px-6 py-6">
              <div className="flex items-baseline gap-3">
                <span className="font-display text-2xl italic text-accent">{c.roman}.</span>
                <h3 className="font-display text-xl font-semibold text-ink">{c.title}</h3>
              </div>
              <p className="mt-3 text-[14px] leading-relaxed text-ink-secondary">{c.body}</p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
