# FrontierAI4S README refresh plan

## Goal
Reposition the repository landing page as the entry point to an open-ended autoresearch benchmark, rather than primarily a runner manual. Serve AI researchers, agent developers, and domain scientists. Keep the README concise; the blog tells the story, the leaderboard reports results, and evaluation docs contain operational details.

## Reference and proposed structure
Follow [Frontier-CS README](https://github.com/FrontierCS/Frontier-CS/blob/main/README.md) for its centered logo/title, compact linked Shields.io badges, dated News immediately below the badges, and closing light/dark Star History chart. Do not copy its lengthy technical sections or citation block.

Final order: Hero + badges → News → Overview → Results (including v0.1 highlights) → Agent Discoveries → Research Environments → Quick Start → Data and licenses → Contributing → Star History.

## Implementation checklist
- [ ] **Hero:** retain existing light/dark logo; use **Automating AI Research for Science** and subtitle “An open-ended benchmark that turns frontier AI-for-science research challenges into executable environments for autoresearch.” Replace the plain text navigation with a centered row of linked Shields.io badges (flat style): Website/Leaderboard (one combined badge if same URL), Blog, Environments, Discoveries, Hugging Face, and Evaluation Guide. Optionally include a dynamic GitHub stars badge. Use existing destinations and no unverified paper/community links. Place News directly after the badge row.
- [ ] **News:** short reverse-chronological dated announcements, starting with the v0.1 public release and a link to its blog. Verify actual publication date before adding; do not invent historical milestones.
- [ ] **Overview:** separate the benchmark definition from the v0.1 experimental protocol. Suggested text: “FrontierAI4S turns frontier research problems across biology, medicine, physics, chemistry, materials science, and beyond into executable, verifiable research environments. AI agents autonomously explore ideas, implement methods, run experiments, and improve their solutions under specified compute and time budgets. Each environment provides a research problem, reproducible starting recipes, development evaluation, and an independent verifier.” Add a compact diagram showing environment → iterative research → submitted solution → sealed held-out verifier → comparison against frontier reference. Do not imply agents access held-out feedback.
- [ ] **v0.1 highlights:** 20 environments; 2,000+ H100 GPU-hours; $40K+ API costs; 48 hours and one H100 per task/agent; Claude Fable 5.2 surpasses frontier references on 7/20, GPT-6 Astra on 3/20; neither reaches the frontier on average. Verify figures and cost scope against release records before publishing. Distinguish aggregate compute from nominal evaluation budgets.
- [ ] **Results:** retain score-over-time and score-per-task images; concise interpretation and score anchors (0 trivial control, 0.5 frontier reference, 1 metric maximum); link to blog and leaderboard. Move detailed hardware and reproducibility settings to EVALUATING.md if not already present.
- [ ] **Agent Discoveries:** explain that runs produce new architectures, training strategies, inference-time optimizations and domain-specific algorithms, not merely scores. Showcase 2–3 verified examples (candidate topics: protein design progressive pruned search, virtual-cell non-DL perturbation prediction, neuron reconstruction). Link https://github.com/openssi-dev/frontierai4s-discoveries. Confirm method names, scores, protocol and validation status; distinguish benchmark wins from externally validated discoveries.
- [ ] **Research Environments:** preserve all 20 task links and objectives; optionally add a frontier-reference column only if each entry is verified from task documentation and comparison protocol. Keep categories readable.
- [ ] **Quick Start:** retain a runnable clone/build, environment preparation, and agent launch example. Preserve self-test and credential prerequisites via explicit instructions or prominent links. Link EVALUATING.md, docs/TASKS.md and TASK_STANDARD.md. Do not silently change runner defaults or claim that defaults reproduce leaderboard settings. Consider a short smoke-test example only if supported and verified.
- [ ] **Contributing:** invite domain scientists to propose problems/build environments, AI researchers to develop/evaluate agents, independent scientific validation, and compute sponsorship. Link issues and verified contact information; invite stars without hype.
- [ ] **Data and licenses:** preserve Hugging Face data links, MIMIC-IV restrictions and vendored license notices. Preserve repository layout information in appropriate documentation. No Citation or BibTeX section for now.
- [ ] **Star History:** final section after Contributing, using a linked star-history.com chart for openssi-dev/FrontierAI4S, with a picture element and separate dark/light sources following the reference README. Check rendering and use real star history, not simulated data.

## Acceptance criteria
- README first screen communicates benchmark positioning and offers direct navigation.
- Release numbers, frontier references, discoveries and claims checked against authoritative project sources; no unsupported scientific claims.
- All 20 tasks remain accessible; all internal links, external links and image paths checked; light/dark rendering reviewed.
- Quick-start commands and prerequisites match runner documentation; no loss of reproducibility instructions after moving details.
- Documentation-only changes; no runner, verifier, task, benchmark result or protocol modifications. No paid API calls or GPU benchmark runs required. Offline syntax/link checks and GitHub-rendered Markdown review are sufficient; record any untested runtime steps.
- Use compact linked badges and News at the top; Star History is last. No Research Opportunities or Citation/BibTeX section. Avoid unnecessary duplicate prose or decorative assets. Use existing result figures; new diagram should be compact and readable.
- Remove this temporary planning document when implementation is complete, before merging.

## Non-goals
No new benchmark runs, no new scientific claims, no website redesign, no changes to scoring or task environments.
