# Final Pipeline Visual Design

**Intent:** Explain final Arpeely ML pipeline end to end to technical and non-technical readers.

**Output:** Editable Mermaid diagram plus polished presentation PNG.

**Flow:** Raw CSV → integrity/split boundary → feature engineering → parallel CTR and win-price tracks → expected-profit simulation → frozen artifacts → one-time protected evaluation → conditional acceptance.

**Required callouts:** Shopping dependence, Non-Shopping global-threshold recall 0, unseen-domain price undercoverage, simulated-not-observed profit, protected test used once after approval.

**Style:** Clean landscape diagram, blue CTR lane, amber price lane, green join/evaluation nodes, red warning callouts. No decorative detail that obscures flow.

**Approaches considered:** Mermaid only (editable but less polished), image only (presentation-ready but hard to maintain), both (selected: source of truth plus shareable visual).

**Non-goals:** New experiments, new pipeline behavior, or production architecture beyond completed Stages 1–11.
