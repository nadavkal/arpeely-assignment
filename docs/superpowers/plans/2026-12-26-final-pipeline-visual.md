# Final Pipeline Visual Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create an editable Mermaid pipeline diagram and matching polished PNG.

**Architecture:** Mermaid Markdown is maintainable source. PNG presents same flow for reports/slides.

**Tech Stack:** Mermaid, image generation.

**Spec:** `docs/superpowers/specs/2026-12-26-final-pipeline-visual-design.md`

## Global Constraints

- Keep all measured findings consistent with `docs/stages/11_evaluation.md`.
- Show Stages 1–11 only.
- Mark profit as simulation, not measured business impact.

## Review Focus

- CTR and price lanes must join only at profit simulation.
- Protected test appears after frozen artifacts.
- Warnings must not look like successful pipeline stages.
- Diagram must remain legible at slide width.
- Mermaid and PNG must convey same pipeline.

---

### Task 1: Editable diagram

**Files:**
- Create: `docs/final-pipeline.md`

- [ ] Write Mermaid flowchart with lanes, gates, outputs, and warnings.
- [ ] Check all Stage 11 values/callouts against final evaluation.

### Task 2: Presentation image

**Files:**
- Create: `figures/final-pipeline.png`

- [ ] Generate polished 16:9 visual using Mermaid structure and exact callouts.
- [ ] Verify image readability and content parity with Mermaid.
