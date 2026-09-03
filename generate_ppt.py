"""Generate Review 2 presentation with speaker notes."""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUTPUT = Path(
    r"C:\Users\yanaj\OneDrive\Documents"
    r"\Context-Aware-Decentralized-Federated-Learning-for-Mobility-Aware-Connected-Vehicles.pptx"
)
FALLBACK_OUTPUT = Path(
    r"C:\Users\yanaj\Desktop\PJT-1"
    r"\Context-Aware-Decentralized-Federated-Learning-for-Mobility-Aware-Connected-Vehicles.pptx"
)

ACCENT = RGBColor(0x1A, 0x56, 0x8E)
DARK = RGBColor(0x1E, 0x1E, 0x1E)
MUTED = RGBColor(0x55, 0x55, 0x55)


def set_notes(slide, text: str) -> None:
    notes = slide.notes_slide
    tf = notes.notes_text_frame
    tf.clear()
    tf.text = text


def add_title(slide, title: str, subtitle: str = "") -> None:
    if slide.shapes.title:
        slide.shapes.title.text = title
        for p in slide.shapes.title.text_frame.paragraphs:
            p.font.size = Pt(32)
            p.font.bold = True
            p.font.color.rgb = ACCENT
    if subtitle and len(slide.placeholders) > 1:
        ph = slide.placeholders[1]
        ph.text = subtitle
        for p in ph.text_frame.paragraphs:
            p.font.size = Pt(18)
            p.font.color.rgb = MUTED


def add_bullets(slide, items: list[str], left=0.6, top=1.5, width=12.0, height=5.5, font_size=18):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(6)


def add_section_header(slide, title: str, subtitle: str = "") -> None:
    add_title(slide, title, subtitle)


def build_presentation() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    title_layout = prs.slide_layouts[0]
    section_layout = prs.slide_layouts[2]

    # Slide 1 - Title
    s = prs.slides.add_slide(title_layout)
    add_title(
        s,
        "Context-Aware Decentralized Federated Learning\nfor Mobility-Aware Connected Vehicles",
        "Hyderabad → Chennai Demonstration | Review 2\n"
        "[Team Names] | Guide: [Guide Name] | [Department]",
    )
    set_notes(
        s,
        "Good morning. We present our preliminary work on context-aware decentralized "
        "federated learning for mobility-aware connected vehicles. Our focus is Indian "
        "inter-city mobility, demonstrated first through a Hyderabad to Chennai scenario. "
        "This is one case study in a framework we plan to generalize across major Indian "
        "cities. Today we cover the problem, literature gap, architecture, modules, "
        "methodology, Raspberry Pi plan, and feasibility.",
    )

    # Slide 2 - Domain & Problem
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Domain Understanding & Problem Definition", "Rubric #1 — 3 marks")
    add_bullets(
        s,
        [
            "Domain: Connected vehicles in heterogeneous Indian urban environments",
            "Core problem: One global model fails when data is private, non-IID, and context-dependent",
            "Gaps: Centralized FL (latency/privacy), single model (mixes rain/fog/congestion), no mobility handoff",
            "Assumptions: Onboard compute; weight-only exchange; RSU aggregation; GPS/toll context detection",
            "Constraints: Cache ≤ 8 models; V2V range 2 km; similarity threshold 0.55",
            "Significance: Privacy-preserving, context-ready intelligence for inter-city travel in India",
        ],
        top=1.8,
    )
    set_notes(
        s,
        "Indian connected vehicles face very different conditions across cities. Hyderabad "
        "has office-hour congestion; Chennai has monsoon and waterlogging; Delhi has fog "
        "and pollution. Vehicles also carry private, non-IID data that cannot be uploaded "
        "to a central cloud. A single global model mixes incompatible environments. Our "
        "problem is to enable decentralized learning where vehicles keep context-specific "
        "models, share only weights, and carry destination knowledge across city boundaries. "
        "This matters for scalable, privacy-preserving intelligence on Indian highways.",
    )

    # Slide 3 - Literature
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Literature Review & Gap Analysis", "Rubric #2 — 3 marks")
    add_bullets(
        s,
        [
            "Centralized DL: high accuracy but needs raw data — not mobile-friendly",
            "Standard FL (FedAvg): privacy via weights but one global model ignores context shift",
            "V2V cooperative perception: low latency but often shares raw/summary data",
            "Edge/RSU aggregation: reduces cloud load but rarely mobility-aware",
            "Research gap: no lightweight framework combining decentralized FL + multi-context cache + inter-city handoff",
            "Our contribution: context-keyed models, V2V gating, city FedAvg, travelling cache at toll gates",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "We reviewed centralized learning, standard federated learning, V2V cooperative "
        "perception, and edge aggregation. Each solves part of the problem but misses "
        "mobility-aware, context-specific model management. Standard FL assumes one global "
        "model, which breaks when a vehicle moves from dry Hyderabad to monsoon Chennai. "
        "Our gap is the combination of decentralized FL, multi-model caching keyed by city "
        "and environment, V2V weight exchange with similarity gating, and toll-gate model "
        "handoff. That combination is our preliminary research contribution.",
    )

    # Slide 4 - Objectives
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Objectives, Scope & Expected Outcomes", "Rubric #3 — 2 marks")
    add_bullets(
        s,
        [
            "Objective: Context-aware decentralized FL for mobile vehicles across Indian cities",
            "Simulate 10 vehicles across 5 cities with non-IID local training",
            "Implement V2V exchange (similarity ≥ 0.55) and city-level FedAvg at RSUs",
            "Demonstrate Hyderabad → Chennai toll-gate cache handoff and model activation",
            "Validate checkpoint portability on Raspberry Pi 5",
            "Out of scope (now): real camera data, production V2V radio, safety-critical AD decisions",
            "Expected: runnable simulation, inter-city demo, Pi proof-of-concept, scalable architecture",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Our primary objective is a framework where vehicles train locally, cache "
        "context-specific models, and activate destination models during travel. In scope "
        "are five Indian cities, ten vehicles, context transforms, cache management, and "
        "a Pi hardware stage. We deliberately exclude real sensor corpora and production "
        "radio protocols in this review phase. Expected outcomes are a working simulation, "
        "a demonstrated Hyderabad to Chennai handoff, Pi-validated local continuation "
        "training, and an architecture that extends to additional city pairs without "
        "redesign.",
    )

    # Slide 5 - Methodology
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Proposed Methodology", "Rubric #4 — 3 marks")
    add_bullets(
        s,
        [
            "Pipeline: MNIST → non-IID partition → context transform → local CNN training",
            "→ V2V weight exchange → city FedAvg → cache update → GPS/toll event → prefetch → activate",
            "Local training: SmallMNISTCNN + Adam + CrossEntropy",
            "V2V: context similarity + weighted blending (α = 0.7)",
            "City aggregation: sample-weighted FedAvg per (city, environment)",
            "Tools: PyTorch, Python, JSON configs; validation via pytest + Pi experiments E0–E4",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Methodology has two phases. Phase one is software simulation on a laptop. We "
        "partition MNIST into non-IID vehicle datasets, apply context transforms for rain, "
        "fog, and congestion, train a small CNN locally, then exchange weights only. V2V "
        "peers blend models if similarity exceeds 0.55. City aggregation points perform "
        "FedAvg separately for each context. Mobility events trigger cache filtering and "
        "destination prefetch. Phase two moves the same checkpoint format to Raspberry Pi "
        "for hardware validation. Unit tests and a structured experiment matrix verify "
        "correctness.",
    )

    # Slide 6 - Architecture
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "System Architecture Overview", "Rubric #5 — 3 marks")
    add_bullets(
        s,
        [
            "Three-tier design: Vehicle (edge) → City RSU → Inter-city toll handoff",
            "Vehicle layer: local training, model cache, V2V exchange (HYD_V1, HYD_V2)",
            "City layer: context-grouped FedAvg at roadside aggregation points",
            "Handoff layer: exit toll uploads source models; entry toll activates destination models",
            "Travelling cache: HYD models + prefetched CHN models carried during inter-city travel",
            "[Insert architecture diagram: Hyderabad → Handoff → Chennai]",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Architecture is decentralized across three layers. Vehicles are edge learners with "
        "a bounded cache of context-specific models. City aggregation points at junctions "
        "and toll areas perform FedAvg grouped by environment, not one city-wide average. "
        "The inter-city handoff layer is key: at Hyderabad exit, HYD_V1 uploads useful "
        "models and prefetches Chennai models before the highway journey. During travel it "
        "maintains a travelling cache. At Chennai entry it activates the best matching "
        "model, such as monsoon, without retraining from scratch.",
    )

    # Slide 7 - Modules
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Module Design", "12 modules — interfaces and responsibilities")
    add_bullets(
        s,
        [
            "Vehicle Agent — local training, active model, metadata",
            "ModelCache — context-keyed storage, eviction, best-for-context selection",
            "ContextSimilarityScorer — location, environment, time, freshness, destination",
            "V2VManager — proximity check, similarity gate, weight blending",
            "CityAggregationPoint — FedAvg per (city, environment); city registry",
            "LocationEventDetector — GPS geofence → toll/entry/exit/intercity events",
            "MNISTPartitionManager + Context Transforms — non-IID data + environment shifts",
            "SimulationEngine + scenario_hyd_to_chennai — orchestration and demo route",
            "Pi modules: train_vehicle.py, verify_checkpoint.py — hardware continuation",
            "Messages carry state_dict + {city, environment, version, samples, accuracy} only",
        ],
        top=1.8,
        font_size=16,
    )
    set_notes(
        s,
        "The system is modular. The Vehicle agent handles training and metadata. ModelCache "
        "stores entries keyed by city and environment with staleness control. "
        "ContextSimilarityScorer and V2VManager decide whether peers should exchange weights. "
        "CityAggregationPoint performs grouped FedAvg. LocationEventDetector converts route "
        "stages and GPS into toll and entry events. Data modules create non-IID partitions "
        "and transforms. SimulationEngine runs rounds and reporting. On Pi, separate scripts "
        "verify and continue training on exported checkpoints. Critically, all communication "
        "uses weight dictionaries plus metadata, never raw images.",
    )

    # Slide 8 - 7-step flow
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "End-to-End Project Flow (7 Steps)", "Matches architecture diagram")
    add_bullets(
        s,
        [
            "1. Local training on private non-IID data → updated CNN weights",
            "2. V2V context gate: similarity ≥ 0.55 → blend & cache; else reject + log",
            "3. City aggregation: group by context → sample-weighted FedAvg → city models",
            "4. HYD exit toll: upload Hyderabad models, pin reusable cache, remove stale entries",
            "5. Prefetch destination: score relevance/similarity/freshness → download CHN models",
            "6. Inter-city transport: travelling cache refreshes Chennai models en route",
            "7. Chennai entry: observe context → activate best model → continue training",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "This slide maps directly to our architecture diagram. Steps one to three happen "
        "inside Hyderabad: local training, gated V2V exchange, and city aggregation into "
        "context models like HYD-normal and HYD-office. Step four is the exit toll, where "
        "HYD_V1 uploads useful Hyderabad weights and cleans stale cache entries while "
        "protecting reusable models. Step five prefetches Chennai models. Step six covers "
        "highway travel with a travelling cache. Step seven is Chennai entry, where the "
        "vehicle observes monsoon or normal conditions and activates the highest-utility "
        "cached model before the next training round.",
    )

    # Slide 9 - Context selection
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Context-Aware Model Selection", "Why multiple models + selection logic")
    add_bullets(
        s,
        [
            "One global model mixes rain, fog, congestion — causes negative transfer",
            "Each vehicle keeps: active model + cached (city, environment) models",
            "Selection priority: (1) exact city+env (2) exact env cross-city (3) best city (4) best cache",
            "Cache utility: similarity 0.35 | accuracy 0.25 | freshness 0.20 | destination 0.20",
            "Staleness: evict if older than 4 rounds",
            "Privacy: raw MNIST images / sensor data never leave the vehicle",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Context-aware selection is central to the project. Different environments imply "
        "different data distributions, so we maintain separate models rather than forcing "
        "one representation. When entering Chennai, the selector prefers an exact Chennai "
        "monsoon model. If unavailable, it falls back to the same environment from another "
        "city, then the best Chennai model, then the best overall cached model. Utility "
        "combines similarity, accuracy, freshness, and destination relevance. Models older "
        "than four rounds are discarded. Throughout, only neural network weights move across "
        "V2V and RSU links, preserving data privacy.",
    )

    # Slide 10 - Demo narrative
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Hyderabad → Chennai Demonstration", "Primary case study")
    add_bullets(
        s,
        [
            "HYD_V1: travelling vehicle (Hyderabad → Chennai, 8 rounds)",
            "HYD_V2: stationary Hyderabad peer — contrasts V2V inside one city",
            "CHE_V1/CHE_V2: Chennai locals contributing monsoon and narrow-road models",
            "R0–R1: Hyderabad driving + office-hour congestion",
            "R2–R3: approach exit → exit toll (cache handoff + prefetch)",
            "R4–R5: leave Hyderabad → inter-city travel with travelling cache",
            "R6–R7: approach Chennai → entry → activate monsoon model → continue training",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Our primary demo follows vehicle HYD_V1 from Hyderabad to Chennai over eight "
        "simulation rounds. HYD_V2 stays in Hyderabad to show in-city V2V learning. "
        "Chennai vehicles contribute local monsoon and narrow-road models to the city "
        "registry. Early rounds cover normal and congested Hyderabad driving. Round three "
        "is the exit toll event. Rounds four and five are inter-city travel. Round six "
        "approaches Chennai in frequent rain, and round seven activates a monsoon-ready "
        "model at entry. The vehicle therefore arrives with relevant intelligence instead "
        "of restarting learning from zero.",
    )

    # Slide 11 - MNIST mapping
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "MNIST Simulation Mapping", "Controlled analogy — not literal traffic data")
    add_bullets(
        s,
        [
            "MNIST does NOT represent real roads — it simulates distribution shift on CPU-friendly data",
            "Normal/dry → standard images | Rain/monsoon → noise + streaks + lower contrast",
            "Fog/pollution → blur + reduced contrast | Congestion → skewed digit distribution",
            "Narrow roads → center crop + resize | Diversions → random affine transforms",
            "Each vehicle sees ~600 samples with 2 dominant digits (non-IID partition)",
            "Same SmallMNISTCNN runs on laptop simulation and Raspberry Pi 5",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "We must be transparent: MNIST is not real traffic video. It is a controlled "
        "analogy for non-IID, context-shifted learning on resource-constrained hardware. "
        "Rain and monsoon are simulated with noise and contrast changes. Fog uses blur. "
        "Congestion uses skewed class distributions. Narrow roads use spatial cropping. "
        "Each vehicle receives a private partition dominated by two digits. This lets us "
        "validate federated logic, cache behavior, and mobility events reproducibly before "
        "moving to real sensor datasets. The same CNN architecture is used in simulation "
        "and on Raspberry Pi, proving portability.",
    )

    # Slide 12 - Generalization
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Generalization to Major Indian Cities", "Hyderabad→Chennai is one demonstration")
    add_bullets(
        s,
        [
            "Configured cities: Hyderabad (HYD), Chennai (CHE), Delhi (DEL), Bangalore (BLR), Kolkata (KOL)",
            "10 vehicles with distinct non-IID partitions and city-specific context profiles",
            "Each city JSON defines GPS, toll points, aggregation point, and environment list",
            "Adding a new city = new profile + routes — same modules, no architecture change",
            "Future inter-city pairs: DEL↔CHN, BLR↔HYD, KOL↔CHE, and national highway corridors",
            "Vision: any vehicle prefetches destination context models before city entry",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Hyderabad to Chennai is our first mobility demonstration, not the final scope. "
        "We already configured five major Indian cities with distinct context profiles: "
        "Delhi fog, Bangalore construction, Kolkata waterlogging, and so on. Ten vehicles "
        "are assigned across these cities. Generalization requires only new JSON city "
        "profiles and vehicle routes; core modules remain unchanged. The long-term vision "
        "is a national framework where any inter-city vehicle prefetches destination "
        "models at exit toll gates and activates the best context match at entry, scaling "
        "across India's heterogeneous urban environments.",
    )

    # Slide 13 - Raspberry Pi
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Raspberry Pi 5: Hardware Implementation Plan", "Edge validation on real device")
    add_bullets(
        s,
        [
            "One Pi 5 = one vehicle (HYD_V1); CPU-only local continuation training",
            "Workflow: laptop checkpoint → prepare_bundle.py → Pi → verify → train → metrics JSON",
            "Loads HYD_V1_final.pt; trains 1 epoch on 600 non-IID samples; saves updated .pt",
            "Experiments E0–E4: compatibility, baseline, rare-digit, context shift, combined",
            "Baseline result (seed 42): ~0.29 s training; digit-0 accuracy 73.7% → 98.9%; model < 1 MiB",
            "Future: multi-Pi V2V over Wi-Fi/MQTT, real GPS, toll-event triggers",
        ],
        top=1.8,
        font_size=16,
    )
    set_notes(
        s,
        "Raspberry Pi validates that our vehicle-side pipeline is not laptop-only. One "
        "Pi 5 represents HYD_V1. We export a simulation checkpoint, bundle it with scripts, "
        "verify architecture compatibility on the Pi, and continue one epoch of local "
        "training on CPU. The Pi writes an updated checkpoint and metrics JSON with "
        "accuracy, per-digit results, and elapsed time. Experiments E0 through E4 test "
        "compatibility, baseline adaptation, rare local observations, and context shift. "
        "Early baseline runs complete in under a second with sub-megabyte models. Next "
        "we add multi-Pi networking and real GPS-driven toll events using the same "
        "weight message format.",
    )

    # Slide 14 - Experiments
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Experimental Design & Metrics", "Simulation + Pi validation")
    add_bullets(
        s,
        [
            "Simulation: 10 vehicles, 8 rounds, 5 cities — accuracy, loss, cache/V2V events",
            "Outputs: CSV/JSON reports, event logs, plots, .pt checkpoints",
            "Pi matrix E0–E4 with seeds 42, 43, 44 — report mean ± std",
            "Acceptance: checkpoint PASS, model < 1 MiB, no OOM, rare-digit gain reported",
            "Hypotheses: portability (H1), local adaptation (H2), rare contribution (H3),",
            "context shift resilience (H5), resource feasibility (H6)",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Evaluation is structured for both simulation and hardware. The simulation tracks "
        "accuracy, loss, cache changes, and V2V accept or reject decisions across eight "
        "rounds. Pi experiments follow a fixed matrix with three random seeds for "
        "reproducibility. Acceptance criteria include successful checkpoint loading, "
        "model size under one megabyte, training completion without memory failure, and "
        "explicit reporting of rare-digit gains and any forgetting on dominant digits. "
        "Six hypotheses cover portability, adaptation, rare local knowledge, context "
        "matching, and resource feasibility on Pi-class hardware.",
    )

    # Slide 15 - Feasibility
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Feasibility, Risks, Ethics & Work Plan", "Rubric #6 — 3 marks")
    add_bullets(
        s,
        [
            "Feasible: software prototype implemented; pytest passing; Pi scripts ready",
            "Risks: Pi OOM → small CNN/600 samples; MNIST ≠ roads → scoped analogy; V2V simulated → same message format for MQTT later",
            "Ethics: weight-only exchange; no safety-critical AD; no raw personal data",
            "Timeline: Review 2 now → Pi E0–E4 (2 wk) → multi-Pi V2V (3 wk) → more cities (4 wk) → final report",
            "Team roles: [simulation / Pi hardware / documentation / testing]",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "The project is feasible at prototype level. Simulation code exists with passing "
        "tests, and Pi training scripts are prepared. Main risks are hardware memory limits, "
        "the MNIST-to-traffic analogy gap, and simulated rather than live V2V links. We "
        "mitigate these with a tiny CNN, explicit scope boundaries, and a message format "
        "designed for future MQTT deployment. Ethically, we exchange weights only and make "
        "no safety-critical driving claims. Our timeline moves from this review to Pi "
        "results, then multi-Pi exchange, additional city pairs, and the final integrated "
        "report.",
    )

    # Slide 16 - Results
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Preliminary Results & Outputs", "Current deliverables")
    add_bullets(
        s,
        [
            "Simulation outputs: simulation_summary.json, simulation.log, plots, checkpoints",
            "Key checkpoint: HYD_V1_final.pt and HYD_V1_selected_chennai_model.pt",
            "Pi outputs: HYD_V1_pi_trained_baseline_seed42_metrics.json",
            "Tests passing: similarity, staleness, aggregation, location events, Pi checkpoint",
            "Event log captures: V2V accept/reject, toll handoff, cache activation at Chennai entry",
            "Demonstrates full 7-step flow end-to-end in software",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "Although this is Review 2, we already have concrete outputs. The simulation "
        "produces summary JSON, detailed logs, metric plots, and vehicle checkpoints. "
        "Logs record V2V decisions, toll-gate cache operations, and Chennai model "
        "activation. Pi-side metrics show successful checkpoint verification and local "
        "continuation with measurable digit-level improvement. Unit tests cover similarity "
        "scoring, cache staleness, FedAvg aggregation, location events, and Pi checkpoint "
        "compatibility. Together these outputs demonstrate that the proposed architecture "
        "is implemented and runnable, not only conceptual.",
    )

    # Slide 17 - Conclusion
    s = prs.slides.add_slide(section_layout)
    add_section_header(s, "Conclusion & Next Steps")
    add_bullets(
        s,
        [
            "Demonstrated: context-aware decentralized FL with mobility-aware cache handoff",
            "Full flow: local train → V2V → city FedAvg → toll prefetch → destination activation",
            "Hyderabad → Chennai case study; architecture scales to 5+ Indian cities",
            "Raspberry Pi pipeline ready for hardware validation",
            "Honest scope: MNIST analogy; not production AD or formal privacy proofs",
            "Next: complete Pi E1–E4, multi-Pi V2V, additional inter-city routes, final report",
        ],
        top=1.8,
        font_size=17,
    )
    set_notes(
        s,
        "In summary, we propose and partially implement a context-aware decentralized "
        "federated learning framework for mobility-aware connected vehicles. The Hyderabad "
        "to Chennai demonstration shows all seven architectural steps, from local training "
        "through toll-gate handoff to destination model activation. The design generalizes "
        "to major Indian cities through configuration, not redesign. Raspberry Pi work "
        "proves edge feasibility. We clearly bound scope around MNIST analogy and non-safety-critical "
        "use. Immediate next steps are full Pi experiments, multi-device weight exchange, "
        "and expansion to additional inter-city corridors for the final report.",
    )

    # Slide 18 - Q&A
    s = prs.slides.add_slide(title_layout)
    add_title(
        s,
        "Thank You",
        "Questions & Discussion\n\n"
        "Context-Aware Decentralized Federated Learning\n"
        "for Mobility-Aware Connected Vehicles",
    )
    set_notes(
        s,
        "Thank you for your attention. We welcome questions on why we use multiple context "
        "models instead of one global model, how weight-only exchange protects privacy, "
        "how MNIST maps to road environments, what happens at toll gates during inter-city "
        "travel, and how Raspberry Pi fits into the overall plan. We can also discuss "
        "scalability to Delhi, Bangalore, and Kolkata, and our timeline toward multi-Pi "
        "V2V deployment. We are happy to walk through the architecture diagram or "
        "simulation logs in more detail if needed.",
    )

    return prs


def main() -> None:
    prs = build_presentation()
    try:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        prs.save(OUTPUT)
        print(f"Saved: {OUTPUT}")
    except OSError:
        prs.save(FALLBACK_OUTPUT)
        print(f"Saved fallback: {FALLBACK_OUTPUT}")


if __name__ == "__main__":
    main()
