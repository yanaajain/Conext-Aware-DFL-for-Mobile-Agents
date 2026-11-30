"""Paired context-cache experiments with independent, horizon-stable routes.

Defaults: 100 rounds, seeds 42--46, four agents and four cache policies.
This is a Python learning simulation, not a NetSim or physical RPi run.
The Cached-DFL adaptation forwards caches and aggregates source-weighted
snapshots; its optimizer/data/mobility differ from the original AAAI setup.
Use --self-test without third-party libraries, or --preflight to check PyTorch.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import traceback
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

VERSION = "context-cache-next-v2"
CONTEXTS = ["Normal", "Rain", "Fog", "Congestion", "Narrow roads", "Construction"]
# A branched road graph containing cycles, rather than a mirrored line.
ZONES = [
    ("City A", "Normal", 0, 1),
    ("City A", "Congestion", 1, 1),
    ("City A", "Construction", 1, 0),
    ("Inter-city", "Narrow roads", 2, 0),
    ("City B", "Normal", 3, 0),
    ("City B", "Rain", 4, 0),
    ("City B", "Fog", 4, 1),
    ("City A", "Fog", 0, 0),
    ("Inter-city", "Normal", 2, 1),
    ("City B", "Construction", 3, 1),
]
ADJ = {
    i: [j for j, right in enumerate(ZONES)
        if abs(left[2] - right[2]) + abs(left[3] - right[3]) == 1]
    for i, left in enumerate(ZONES)
}
POLICIES = {
    "cached_relay": dict(aware=False, guard=False, label="Cached-DFL adaptation"),
    "cached_relay_guard": dict(aware=False, guard=True, label="Cached-DFL + validation guard"),
    "context_aware": dict(aware=True, guard=False, label="Context-aware DFL"),
    "context_aware_guard": dict(aware=True, guard=True, label="Context-aware DFL + validation guard"),
}
SUMMARY_METRICS = [
    "final_accuracy", "last_10_round_accuracy", "mean_accuracy",
    "mean_transition_round_accuracy", "mean_transition_first_3_round_accuracy",
    "negative_aggregation_frequency", "total_model_bytes", "runtime_seconds",
]


def workspace_root():
    return Path(__file__).resolve().parents[2]


def stable_seed(seed, *parts):
    text = "|".join(map(str, (seed, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (2**31)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def verify_data_splits(train_ids, validation_ids, test_ids, expected_counts):
    """Fail before training if any held-out validation ID enters any vehicle's training."""
    if len(train_ids) != len(validation_ids):
        raise ValueError("Every vehicle must have its own validation split.")
    all_train = [int(index) for ids in train_ids for index in ids]
    all_validation = [int(index) for ids in validation_ids for index in ids]
    all_test = [int(index) for index in test_ids]
    groups = {"train": all_train, "validation": all_validation, "test": all_test}
    for split, ids in groups.items():
        if len(ids) != expected_counts[split]:
            raise ValueError(f"Unexpected {split} sample count: {len(ids)}.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Repeated {split} IDs or overlapping vehicle ownership.")
        population = 10000 if split == "test" else 60000
        if any(index < 0 or index >= population for index in ids):
            raise ValueError(f"Out-of-range MNIST {split} sample ID.")
    overlap = set(all_train) & set(all_validation)
    if overlap:
        raise ValueError(
            f"Validation leakage: {len(overlap)} original images occur in training and validation.")
    if any(not ids for ids in train_ids) or any(not ids for ids in validation_ids):
        raise ValueError("Every vehicle needs nonempty training and private validation data.")
    # Train/validation indices address MNIST's original training split.
    # Test indices address its separate original test split; equal integer offsets
    # across these namespaces do not identify the same sample.
    namespaced_train = {f"mnist_train:{index}" for index in all_train}
    namespaced_validation = {f"mnist_train:{index}" for index in all_validation}
    namespaced_test = {f"mnist_test:{index}" for index in all_test}
    if namespaced_test & (namespaced_train | namespaced_validation):
        raise ValueError("Held-out test IDs overlap the learning split.")
    digest = lambda ids: hashlib.sha256(
        "\n".join(map(str, sorted(ids))).encode()).hexdigest()
    return dict(
        training_disjoint_validation=True,
        validation_excluded_from_every_vehicle_training_set=True,
        private_validation_sets_disjoint=True,
        training_sets_disjoint=True,
        original_test_split_held_out=True,
        train_validation_overlap_count=len(overlap),
        sample_counts={split:len(ids) for split, ids in groups.items()},
        private_validation_counts=[len(ids) for ids in validation_ids],
        training_original_id_sha256=digest(all_train),
        validation_original_id_sha256=digest(all_validation),
        test_original_id_sha256=digest(all_test),
        check_stage="Before context transformations, minibatch creation or training.",
        transformed_data_rule="Every transformed view preserves its original split ownership.",
        test_id_namespace="mnist_test",
        train_validation_id_namespace="mnist_train",
    )


def observe(zone):
    city, context, x, y = ZONES[int(zone)]
    return dict(city=city, context=context, x=x, y=y, zone=int(zone))


def generate_routes(seed, horizon, vehicles, min_dwell, max_dwell):
    """Each car owns its RNG. Increasing horizon cannot alter a route prefix."""
    starts = [0, 1, 5, 6, 2, 9, 7, 4, 8, 3]
    rows = []
    for agent in range(vehicles):
        rng = random.Random(stable_seed(seed, "route", agent))
        zone = starts[agent % len(starts)]
        next_zone = rng.choice(ADJ[zone])
        next_move = 1 + rng.randint(min_dwell, max_dwell)
        for round_ in range(1, horizon + 1):
            changed = round_ == next_move
            if changed:
                zone = next_zone
                next_zone = rng.choice(ADJ[zone])
                next_move = round_ + rng.randint(min_dwell, max_dwell)
            observation = observe(zone)
            rows.append(dict(
                round=round_, agent_id=f"car{agent + 1}", zone=zone,
                city=observation["city"], environment=observation["context"],
                x_position=observation["x"], y_position=observation["y"],
                next_zone=next_zone, next_move_round=next_move,
                route_event="transition" if changed else "stay",
            ))
    return sorted(rows, key=lambda row: (row["round"], int(row["agent_id"][3:])))


def validate_routes(rows, rounds, vehicles):
    """Reject missing rows, duplicate rows, teleportation and false look-ahead."""
    table = {}
    expected_agents = {f"car{i + 1}" for i in range(vehicles)}
    for raw in rows:
        row = dict(raw)
        for field in ["round", "zone", "next_zone", "next_move_round"]:
            row[field] = int(row[field])
        key = row["round"], row["agent_id"]
        if key in table or row["agent_id"] not in expected_agents:
            raise ValueError(f"Duplicate or invalid route row: {key}")
        if not 0 <= row["zone"] < len(ZONES):
            raise ValueError(f"Invalid zone in {key}")
        if row["next_zone"] not in ADJ[row["zone"]] or row["next_move_round"] <= row["round"]:
            raise ValueError(f"Invalid next movement in {key}")
        # Coordinates/context always come from the declared graph, not CSV claims.
        obs = observe(row["zone"])
        row.update(city=obs["city"], environment=obs["context"],
                   x_position=obs["x"], y_position=obs["y"])
        table[key] = row
    for agent in expected_agents:
        for round_ in range(1, rounds + 1):
            if (round_, agent) not in table:
                raise ValueError(f"Missing route row for {agent}, round {round_}")
            if round_ > 1:
                old, new = table[round_ - 1, agent], table[round_, agent]
                expected_zone = old["next_zone"] if old["next_move_round"] == round_ else old["zone"]
                if new["zone"] != expected_zone:
                    raise ValueError(f"Inconsistent movement for {agent}, round {round_}")
                if new["zone"] != old["zone"] and new["zone"] not in ADJ[old["zone"]]:
                    raise ValueError("Routes must move along graph edges.")
    return table


def similarity(left, right):
    if left == right:
        return 1.0
    if {left, right} <= {"Normal", "Congestion"}:
        return 0.8
    if {left, right} <= {"Rain", "Fog"} or {left, right} <= {"Narrow roads", "Construction"}:
        return 0.6
    return 0.2


def score(entry, city, context, round_, freshness_tau):
    compatible = similarity(entry["context"], context)
    freshness = math.exp(-max(0, round_ - entry["origin_round"]) / freshness_tau)
    relevance = 0.6 * (entry["city"] == city) + 0.4 * (entry["context"] == context)
    utility = (0.35 * compatible + 0.25 * entry["source_validation_accuracy"]
               + 0.20 * freshness + 0.20 * relevance)
    tier = (1 if entry["city"] == city and entry["context"] == context else
            2 if entry["context"] == context else 3 if entry["city"] == city else 4)
    return dict(similarity=compatible, freshness=freshness,
                destination_relevance=relevance, utility=utility, tier=tier)


def ranked_compatible(entries, obs, round_, args):
    entries = [entry for entry in entries
               if similarity(entry["context"], obs["context"]) >= args.threshold]
    return sorted(entries, key=lambda entry: (
        score(entry, obs["city"], obs["context"], round_, args.freshness_tau)["tier"],
        -score(entry, obs["city"], obs["context"], round_, args.freshness_tau)["utility"],
        -entry["origin_round"], entry["id"],
    ))


def guard_passes(candidate_accuracy, active_accuracy, margin):
    # Require a genuine improvement even if --guard-margin is zero.
    improvement = candidate_accuracy - active_accuracy
    return improvement > 1e-12 and improvement + 1e-12 >= margin


class ModelCache:
    """Immutable snapshot references with bounded admission and origin timestamps."""
    def __init__(self, aware, capacity, max_staleness, freshness_tau):
        self.aware = aware
        self.capacity = capacity
        self.max_staleness = max_staleness
        self.freshness_tau = freshness_tau
        self.entries = OrderedDict()

    def key(self, entry):
        if self.aware:
            return entry["source"], entry["city"], entry["context"]
        # Paper-inspired baseline: one newest snapshot per original source.
        return (entry["source"],)

    def prune(self, round_):
        removed = []
        for key, entry in list(self.entries.items()):
            if round_ - entry["origin_round"] >= self.max_staleness:
                removed.append(entry["id"])
                del self.entries[key]
        return removed

    def needs(self, entry):
        old = self.entries.get(self.key(entry))
        return old is None or entry["origin_round"] > old["origin_round"]

    def admit(self, entry, round_, obs, protected_id=None):
        if round_ - entry["origin_round"] >= self.max_staleness or not self.needs(entry):
            return False, []
        self.entries[self.key(entry)] = entry
        self.entries.move_to_end(self.key(entry))
        evicted = []
        while len(self.entries) > self.capacity:
            choices = [key for key, value in self.entries.items() if value["id"] != protected_id]
            if not choices:
                raise RuntimeError("Cache capacity could not preserve the local snapshot.")
            if self.aware:
                victim = min(choices, key=lambda key: (
                    score(self.entries[key], obs["city"], obs["context"], round_,
                          self.freshness_tau)["utility"],
                    self.entries[key]["origin_round"], self.entries[key]["id"],
                ))
            else:
                # The source paper's LRU rule sorts by original training timestamp.
                victim = min(choices, key=lambda key: (
                    self.entries[key]["origin_round"], self.entries[key]["id"],
                ))
            evicted.append(self.entries[victim]["id"])
            del self.entries[victim]
        return True, evicted


def load_backend():
    global np, torch, nn, MNIST, TF, plt
    import numpy as np
    import torch
    from torch import nn
    from torchvision.datasets import MNIST
    from torchvision.transforms import functional as TF
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


def make_model():
    class SmallMNISTCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.fc1 = nn.Linear(32 * 7 * 7, 64)
            self.fc2 = nn.Linear(64, 10)

        def forward(self, x):
            x = self.pool(nn.functional.relu(self.conv1(x)))
            x = self.pool(nn.functional.relu(self.conv2(x)))
            return self.fc2(nn.functional.relu(self.fc1(torch.flatten(x, 1))))
    return SmallMNISTCNN()


def transform(x, context, seed):
    generator = torch.Generator().manual_seed(seed)
    if context == "Rain":
        noise = torch.randn(x.shape, generator=generator) * 0.16
        streaks = (torch.rand((len(x), 1, 1, 28), generator=generator) > 0.91).float() * 0.22
        return (x + noise + streaks).clamp(0, 1)
    if context == "Fog":
        return 0.3 + 0.55 * TF.gaussian_blur(x, [5, 5], [1.5, 1.5])
    if context == "Narrow roads":
        return TF.resize(TF.center_crop(x, [24, 24]), [28, 28], antialias=True)
    if context == "Construction":
        return TF.affine(x, angle=12, translate=[2, 1], scale=0.95, shear=3)
    return x.clone()


def clone_state(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def state_digest(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def average(entries):
    """Identical sample-count weighting for both cache policy families."""
    if not entries:
        raise ValueError("Cannot aggregate an empty set.")
    weights = [entry["samples"] for entry in entries]
    total = sum(weights)
    return {
        key: sum(entry["state"][key] * (weight / total)
                 for entry, weight in zip(entries, weights))
        for key in entries[0]["state"]
    }


def find_data_dir(root, requested):
    if requested:
        return Path(requested).expanduser().resolve()
    candidates = [
        root / "experiments/mnist_context_50/data",
        root / "location_based_dfl_mobile_agents_draft/data",
    ]
    for candidate in candidates:
        if (candidate / "MNIST/raw/train-images-idx3-ubyte").is_file():
            return candidate
    return candidates[0]


class LearningProblem:
    def __init__(self, args, seed, out, data_dir):
        self.args, self.seed, self.out = args, seed, out
        self.device = torch.device(args.device)
        self.net = make_model().to(self.device)
        self.initial = clone_state(self.net.state_dict())
        self.model_bytes = sum(value.numel() * value.element_size() for value in self.initial.values())
        self.evaluation_calls = 0
        train = MNIST(str(data_dir), train=True, download=args.download)
        test = MNIST(str(data_dir), train=False, download=args.download)
        rng = np.random.default_rng(stable_seed(seed, "partition"))
        train_ids, val_ids = [[] for _ in range(args.vehicles)], [[] for _ in range(args.vehicles)]
        test_ids = []
        manifests, distributions = [], []
        for digit in range(10):
            pool = rng.permutation(np.flatnonzero(train.targets.numpy() == digit))
            validation_total = args.validation_samples // 10
            held = pool[:validation_total]
            for agent, chunk in enumerate(np.split(held, args.vehicles)):
                val_ids[agent].extend(map(int, chunk))
            chosen = pool[validation_total:validation_total + args.train_samples // 10]
            if len(chosen) != args.train_samples // 10:
                raise ValueError(f"Insufficient digit-{digit} samples for requested budgets.")
            dominant = digit % args.vehicles
            cut = int(len(chosen) * args.dominant_fraction)
            train_ids[dominant].extend(map(int, chosen[:cut]))
            others = [agent for agent in range(args.vehicles) if agent != dominant]
            for agent, chunk in zip(others, np.array_split(chosen[cut:], len(others))):
                train_ids[agent].extend(map(int, chunk))
            test_pool = rng.permutation(np.flatnonzero(test.targets.numpy() == digit))
            test_ids.extend(map(int, test_pool[:args.test_samples // 10]))
        self.split_verification = verify_data_splits(
            train_ids, val_ids, test_ids,
            dict(train=args.train_samples, validation=args.validation_samples,
                 test=args.test_samples))
        save_json(out / "split_verification.json", self.split_verification)
        for split, lists in [("train", train_ids), ("validation", val_ids)]:
            for agent, ids in enumerate(lists):
                for index in ids:
                    manifests.append(dict(sample_id=f"mnist_train:{index}", split=split,
                                          agent_id=f"car{agent + 1}", digit=int(train.targets[index])))
        for index in test_ids:
            manifests.append(dict(sample_id=f"mnist_test:{index}", split="test",
                                  agent_id="shared_test", digit=int(test.targets[index])))
        for agent, ids in enumerate(train_ids):
            for digit in range(10):
                distributions.append(dict(agent_id=f"car{agent + 1}", digit=digit,
                    count=int((train.targets[ids] == digit).sum()), total_samples=len(ids)))
        save_csv(out / "dataset_manifest.csv", manifests)
        save_csv(out / "dataset_distribution.csv", distributions)
        self.train_counts = list(map(len, train_ids))
        self.train_data, self.validation_data, self.test_data = {}, {}, {}

        def tensors(base, ids, context, transform_seed):
            x = base.data[ids].float().unsqueeze(1) / 255.0
            y = base.targets[ids].clone()
            return transform(x, context, transform_seed), y

        def congestion_subset(ids, base):
            return [index for index in ids if int(base.targets[index]) < 4 or index % 4 == 0]

        for context in CONTEXTS:
            context_test_ids = congestion_subset(test_ids, test) if context == "Congestion" else test_ids
            self.test_data[context] = tensors(test, context_test_ids, context,
                                             stable_seed(seed, "test_transform"))
            for agent in range(args.vehicles):
                context_val_ids = congestion_subset(val_ids[agent], train) if context == "Congestion" else val_ids[agent]
                self.validation_data[agent, context] = tensors(
                    train, context_val_ids, context, stable_seed(seed, "validation_transform", agent))
                self.train_data[agent, context] = tensors(
                    train, train_ids[agent], context, stable_seed(seed, "training_transform", agent))
        self.metadata = dict(
            train_counts=self.train_counts, model_weight_bytes=self.model_bytes,
            parameters=sum(value.numel() for value in self.initial.values()),
            private_validation_counts={f"car{a + 1}:{c}":len(self.validation_data[a, c][1])
                                       for a in range(args.vehicles) for c in CONTEXTS},
            test_counts={c:len(self.test_data[c][1]) for c in CONTEXTS},
            initial_weights_sha256=state_digest(self.initial),
        )
        save_json(out / "evaluation.json", self.metadata)

    def evaluate(self, state, data):
        self.evaluation_calls += 1
        self.net.load_state_dict(state)
        self.net.eval()
        x, y = data
        correct, loss = 0, 0.0
        with torch.no_grad():
            for offset in range(0, len(y), 256):
                xb = x[offset:offset + 256].to(self.device)
                yb = y[offset:offset + 256].to(self.device)
                logits = self.net(xb)
                correct += int((logits.argmax(1) == yb).sum())
                loss += float(nn.functional.cross_entropy(logits, yb, reduction="sum"))
        return correct / len(y), loss / len(y)

    def validation(self, state, agent, context):
        return self.evaluate(state, self.validation_data[agent, context])[0]

    def test(self, state, context):
        return self.evaluate(state, self.test_data[context])[0]

    def train(self, state, agent, context, round_):
        self.net.load_state_dict(state)
        self.net.train()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.args.lr)
        x, y = self.train_data[agent, context]
        loss_sum, count = 0.0, 0
        for epoch in range(self.args.local_epochs):
            generator = torch.Generator().manual_seed(
                stable_seed(self.seed, "minibatches", agent, round_, epoch))
            if context == "Congestion":
                order = torch.multinomial(torch.where(y < 4, 4.0, 1.0), len(y),
                                          replacement=True, generator=generator)
            else:
                order = torch.randperm(len(y), generator=generator)
            for offset in range(0, len(y), self.args.batch_size):
                index = order[offset:offset + self.args.batch_size]
                xb, yb = x[index].to(self.device), y[index].to(self.device)
                optimizer.zero_grad()
                logits = self.net(xb)
                loss = nn.functional.cross_entropy(logits, yb)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(index)
                count += len(index)
        return clone_state(self.net.state_dict()), loss_sum / count

    def entry(self, state, agent, observation, round_):
        checksum = state_digest(state)
        return dict(id=f"car{agent + 1}-r{round_}-z{observation['zone']}-{checksum[:12]}",
                    source=f"car{agent + 1}", city=observation["city"],
                    context=observation["context"], origin_round=round_,
                    samples=self.train_counts[agent], state=state, sha256=checksum,
                    source_validation_accuracy=self.validation(state, agent, observation["context"]))


def run_method(problem, args, method, route, out):
    policy = POLICIES[method]
    aware, guarded = policy["aware"], policy["guard"]
    start = time.perf_counter()
    initial_calls = problem.evaluation_calls
    states = [clone_state(problem.initial) for _ in range(args.vehicles)]
    caches = [ModelCache(aware, args.cache_capacity, args.max_staleness,
                         args.freshness_tau) for _ in states]
    previous_zones = [None] * args.vehicles
    metrics, transitions, decisions, messages, guards, evictions = [], [], [], [], [], []
    endpoint_records = []
    max_cache_entries = 0
    method_dir = out / method
    method_dir.mkdir(parents=True, exist_ok=True)

    for round_ in range(1, args.rounds + 1):
        rows = [route[round_, f"car{i + 1}"] for i in range(args.vehicles)]
        observations = [observe(row["zone"]) for row in rows]
        contacts = {
            (i, j) for i in range(args.vehicles) for j in range(args.vehicles)
            if i != j and math.hypot(observations[i]["x"] - observations[j]["x"],
                                    observations[i]["y"] - observations[j]["y"]) <= args.distance
        }
        events_this_round = {}
        for agent, obs in enumerate(observations):
            for removed in caches[agent].prune(round_):
                evictions.append(dict(round=round_, agent_id=f"car{agent + 1}",
                                      model_id=removed, reason="origin_timestamp_expired"))
            if previous_zones[agent] is not None and previous_zones[agent] != obs["zone"]:
                before = problem.test(states[agent], obs["context"])
                selected = None
                current_val = None
                reason = "cached baseline retains active weights before local training"
                if aware:
                    candidates = ranked_compatible(caches[agent].entries.values(), obs, round_, args)
                    selected = candidates[0] if candidates else None
                    reason = "no compatible cached model"
                    if selected is not None:
                        reason = "compatible tier/utility selection"
                        if guarded:
                            current_val = problem.validation(states[agent], agent, obs["context"])
                            candidate_val = problem.validation(selected["state"], agent, obs["context"])
                            accepted = guard_passes(candidate_val, current_val, args.guard_margin)
                            guards.append(dict(round=round_, agent_id=f"car{agent + 1}",
                                stage="handoff", candidate_id=selected["id"],
                                active_validation_accuracy=current_val,
                                candidate_validation_accuracy=candidate_val, accepted=accepted))
                            if not accepted:
                                selected = None
                                reason = "destination-local validation guard retained active weights"
                    for entry in caches[agent].entries.values():
                        details = score(entry, obs["city"], obs["context"], round_, args.freshness_tau)
                        decisions.append(dict(round=round_, agent_id=f"car{agent + 1}",
                            stage="handoff", model_id=entry["id"], origin_source=entry["source"],
                            source_validation_accuracy=entry["source_validation_accuracy"], **details,
                            compatible=details["similarity"] >= args.threshold,
                            selected=selected is entry))
                if selected is not None:
                    states[agent] = clone_state(selected["state"])
                    caches[agent].entries.move_to_end(caches[agent].key(selected))
                after = problem.test(states[agent], obs["context"])
                event = dict(
                    round=round_, agent_id=f"car{agent + 1}",
                    source_zone=previous_zones[agent], destination_zone=obs["zone"],
                    destination_context=obs["context"], pre_activation_accuracy=before,
                    post_activation_accuracy=after, activation_delta_pp=100 * (after - before),
                    cache_activated=selected is not None, reason=reason,
                    transition_round_accuracy=None, accuracy_after_one_round=None,
                    accuracy_after_three_rounds=None, first_3_round_mean=None,
                    recovery_rounds=None, destination_accuracy_window=[],
                )
                transitions.append(event)
                events_this_round[agent] = event
            previous_zones[agent] = obs["zone"]

        trained, entries, local_losses = [], [], []
        for agent, obs in enumerate(observations):
            state, loss = problem.train(states[agent], agent, obs["context"], round_)
            if round_ == 1 and state_digest(state) == state_digest(problem.initial):
                raise AssertionError("Local training did not change model weights.")
            trained.append(state)
            local_losses.append(loss)
            entry = problem.entry(state, agent, obs, round_)
            entries.append(entry)
            _, removed = caches[agent].admit(entry, round_, obs, protected_id=entry["id"])
            for model_id in removed:
                evictions.append(dict(round=round_, agent_id=f"car{agent + 1}",
                                      model_id=model_id, reason="capacity_eviction"))

        # Immutable pre-exchange snapshots prevent same-round multi-hop relaying.
        snapshots = [list(cache.entries.values()) for cache in caches]
        for sender, receiver in sorted(contacts):
            obs = observations[receiver]
            package = sorted(snapshots[sender], key=lambda entry: (
                -entry["origin_round"], entry["source"], entry["context"]))
            for entry in package:
                # A receiver already owns its newest source model.
                if entry["source"] == f"car{receiver + 1}" or not caches[receiver].needs(entry):
                    continue
                if round_ - entry["origin_round"] >= args.max_staleness:
                    continue
                accepted = not aware or similarity(entry["context"], obs["context"]) >= args.threshold
                messages.append(dict(round=round_, sender=f"car{sender + 1}",
                    receiver=f"car{receiver + 1}", origin_source=entry["source"],
                    origin_round=entry["origin_round"], model_id=entry["id"],
                    transfer_type="direct" if entry["source"] == f"car{sender + 1}" else "cache_relay",
                    source_context=entry["context"], destination_context=obs["context"],
                    accepted=accepted, model_bytes=problem.model_bytes if accepted else 0,
                    model_sha256=entry["sha256"], receiver_distance=math.hypot(
                        observations[sender]["x"] - obs["x"], observations[sender]["y"] - obs["y"])))
                if accepted:
                    _, removed = caches[receiver].admit(entry, round_, obs,
                                                       protected_id=entries[receiver]["id"])
                    for model_id in removed:
                        evictions.append(dict(round=round_, agent_id=f"car{receiver + 1}",
                                              model_id=model_id, reason="capacity_eviction"))

        # Both families use the same sample-weighted aggregation formula.
        # Context-aware aggregation contributes at most one snapshot per source.
        for agent, obs in enumerate(observations):
            selected = [entries[agent]]
            foreign = [entry for entry in caches[agent].entries.values()
                       if entry["source"] != f"car{agent + 1}"]
            if aware:
                seen_sources = set()
                for entry in ranked_compatible(foreign, obs, round_, args):
                    if entry["source"] not in seen_sources:
                        selected.append(entry)
                        seen_sources.add(entry["source"])
            else:
                selected.extend(foreign)
            proposed = average(selected)
            local_test = problem.test(trained[agent], obs["context"])
            proposal_test = problem.test(proposed, obs["context"])
            accepted = True
            if guarded and len(selected) > 1:
                local_val = problem.validation(trained[agent], agent, obs["context"])
                proposal_val = problem.validation(proposed, agent, obs["context"])
                accepted = guard_passes(proposal_val, local_val, args.guard_margin)
                guards.append(dict(round=round_, agent_id=f"car{agent + 1}",
                    stage="aggregation", candidate_id="cache_weighted_aggregate",
                    active_validation_accuracy=local_val,
                    candidate_validation_accuracy=proposal_val, accepted=accepted))
            states[agent] = proposed if accepted else trained[agent]
            final_test = proposal_test if accepted else local_test
            metrics.append(dict(round=round_, agent_id=f"car{agent + 1}",
                city=obs["city"], context=obs["context"], test_accuracy=final_test,
                train_loss=local_losses[agent], local_test_accuracy=local_test,
                proposed_aggregate_test_accuracy=proposal_test,
                actual_aggregation_delta_pp=100 * (final_test - local_test),
                aggregation_accepted=accepted, aggregate_source_count=len(selected),
                cache_entries=len(caches[agent].entries),
                cache_weight_bytes=len(caches[agent].entries) * problem.model_bytes))
            max_cache_entries = max(max_cache_entries, len(caches[agent].entries))
            if agent in events_this_round:
                events_this_round[agent]["transition_round_accuracy"] = final_test

        # Prefetch uses known route metadata, never destination test labels.
        # Offers come from the same pre-exchange snapshots, at reachable peers.
        if aware and args.prefetch_window > 0:
            for receiver, row in enumerate(rows):
                if not 0 < row["next_move_round"] - round_ <= args.prefetch_window:
                    continue
                target = observe(row["next_zone"])
                offers = {}
                for sender in range(args.vehicles):
                    if (sender, receiver) not in contacts:
                        continue
                    for entry in snapshots[sender]:
                        if (entry["source"] == f"car{receiver + 1}"
                                or not caches[receiver].needs(entry)
                                or round_ - entry["origin_round"] >= args.max_staleness):
                            continue
                        offers.setdefault(entry["id"], (sender, entry))
                candidates = ranked_compatible([pair[1] for pair in offers.values()],
                                               target, round_, args)
                if candidates:
                    chosen = candidates[0]
                    sender, _ = offers[chosen["id"]]
                    # Destination metadata scores prefetch admission/eviction.
                    # No future labeled validation is consulted.
                    _, removed = caches[receiver].admit(chosen, round_, target,
                                                       protected_id=entries[receiver]["id"])
                    messages.append(dict(round=round_, sender=f"car{sender + 1}",
                        receiver=f"car{receiver + 1}", origin_source=chosen["source"],
                        origin_round=chosen["origin_round"], model_id=chosen["id"],
                        transfer_type="prefetch", source_context=chosen["context"],
                        destination_context=target["context"], accepted=True,
                        model_bytes=problem.model_bytes, model_sha256=chosen["sha256"],
                        receiver_distance=math.hypot(
                            observations[sender]["x"] - observations[receiver]["x"],
                            observations[sender]["y"] - observations[receiver]["y"])))
                    for model_id in removed:
                        evictions.append(dict(round=round_, agent_id=f"car{receiver + 1}",
                                              model_id=model_id, reason="prefetch_capacity_eviction"))
                for entry in candidates:
                    details = score(entry, target["city"], target["context"], round_, args.freshness_tau)
                    decisions.append(dict(round=round_, agent_id=f"car{receiver + 1}",
                        stage="route_metadata_prefetch", model_id=entry["id"],
                        origin_source=entry["source"],
                        source_validation_accuracy=entry["source_validation_accuracy"], **details,
                        compatible=True, selected=bool(candidates and entry is candidates[0])))

        max_cache_entries = max(max_cache_entries, *(len(cache.entries) for cache in caches))
        # Evaluate past transition destination sets; these results never guide selection.
        for event in transitions:
            age = round_ - event["round"]
            if age < 0:
                continue
            agent = int(event["agent_id"][3:]) - 1
            same_context = observations[agent]["context"] == event["destination_context"]
            if age <= 3 or (event["recovery_rounds"] is None and same_context):
                accuracy = problem.test(states[agent], event["destination_context"])
                if age < 3:
                    event["destination_accuracy_window"].append(accuracy)
                if age == 1:
                    event["accuracy_after_one_round"] = accuracy
                if age == 3:
                    event["accuracy_after_three_rounds"] = accuracy
                if event["recovery_rounds"] is None and same_context and accuracy >= event["pre_activation_accuracy"]:
                    event["recovery_rounds"] = age
                if len(event["destination_accuracy_window"]) == 3:
                    event["first_3_round_mean"] = statistics.mean(event["destination_accuracy_window"])
        mean_accuracy = statistics.mean(row["test_accuracy"] for row in metrics[-args.vehicles:])
        if round_ in {50, 100, 200, args.rounds}:
            endpoint_records.append(dict(round=round_, mean_accuracy=mean_accuracy,
                cumulative_model_bytes=sum(row["model_bytes"] for row in messages),
                mean_accuracy_so_far=statistics.mean(row["test_accuracy"] for row in metrics)))
        if round_ % args.log_every == 0 or round_ == 1 or round_ == args.rounds:
            print(f"seed={problem.seed} method={method} round={round_}/{args.rounds} "
                  f"accuracy={mean_accuracy:.4f}", flush=True)
            save_csv(method_dir / "accuracy_by_round.csv", metrics)
            save_csv(method_dir / "model_transfers.csv", messages)
            save_csv(method_dir / "activation_decisions.csv", decisions)
            save_csv(method_dir / "validation_guards.csv", guards)
            save_csv(method_dir / "cache_evictions.csv", evictions)
            public_events = [{key:value for key,value in event.items()
                              if key != "destination_accuracy_window"} for event in transitions]
            save_csv(method_dir / "context_switch_accuracy.csv", public_events)
        assert all(len(cache.entries) <= args.cache_capacity for cache in caches)

    assert len(metrics) == args.rounds * args.vehicles
    assert all(0 <= row["test_accuracy"] <= 1 for row in metrics)
    assert all(row["receiver_distance"] <= args.distance + 1e-12 for row in messages)
    assert all(not aware or similarity(row["source_context"], row["destination_context"]) >= args.threshold
               for row in messages if row["accepted"])
    actual_transitions = sum(
        route[round_, f"car{agent + 1}"]["zone"] != route[round_ - 1, f"car{agent + 1}"]["zone"]
        for round_ in range(2, args.rounds + 1) for agent in range(args.vehicles))
    assert len(transitions) == actual_transitions
    finite_mean = lambda values: statistics.mean(values) if values else None
    summary = dict(
        method=method, seed=problem.seed, rounds=args.rounds,
        final_accuracy=statistics.mean(row["test_accuracy"] for row in metrics[-args.vehicles:]),
        last_10_round_accuracy=statistics.mean(
            row["test_accuracy"] for row in metrics if row["round"] > max(0, args.rounds - 10)),
        mean_accuracy=statistics.mean(row["test_accuracy"] for row in metrics),
        mean_transition_round_accuracy=finite_mean([event["transition_round_accuracy"] for event in transitions]),
        mean_transition_first_3_round_accuracy=finite_mean(
            [event["first_3_round_mean"] for event in transitions if event["first_3_round_mean"] is not None]),
        transition_count=len(transitions),
        complete_3_round_transition_windows=sum(event["first_3_round_mean"] is not None for event in transitions),
        cache_activations=sum(event["cache_activated"] for event in transitions),
        negative_activations=sum(event["activation_delta_pp"] < 0 for event in transitions),
        negative_aggregation_frequency=statistics.mean(
            row["actual_aggregation_delta_pp"] < 0 for row in metrics),
        mean_recovery_rounds=finite_mean(
            [event["recovery_rounds"] for event in transitions if event["recovery_rounds"] is not None]),
        unrecovered_transitions=sum(event["recovery_rounds"] is None for event in transitions),
        accepted_transfers=sum(row["accepted"] for row in messages),
        rejected_probes=sum(not row["accepted"] for row in messages),
        relay_transfers=sum(row["accepted"] and row["transfer_type"] == "cache_relay" for row in messages),
        prefetch_transfers=sum(row["transfer_type"] == "prefetch" for row in messages),
        total_model_bytes=sum(row["model_bytes"] for row in messages),
        runtime_seconds=time.perf_counter() - start,
        evaluation_calls=problem.evaluation_calls - initial_calls,
        max_cache_weight_bytes=max_cache_entries * problem.model_bytes,
        theoretical_cache_capacity_bytes=args.cache_capacity * problem.model_bytes,
        validation_guard_rejections=sum(not row["accepted"] for row in guards),
    )
    checkpoint = dict(method=method, seed=problem.seed, states=states,
                      caches=[dict(cache.entries) for cache in caches],
                      initial_weights_sha256=problem.metadata["initial_weights_sha256"])
    torch.save(checkpoint, method_dir / "final_checkpoint.pt")
    save_csv(method_dir / "endpoint_comparison.csv", endpoint_records)
    save_json(method_dir / "summary.json", summary)
    save_json(method_dir / "verification.json", dict(
        method_round_coverage=True, route_validated=True, transfers_follow_links=True,
        cache_capacity_respected=True, context_gates_respected=True,
        training_disjoint_validation=problem.split_verification["training_disjoint_validation"],
        validation_excluded_from_every_vehicle_training_set=
            problem.split_verification["validation_excluded_from_every_vehicle_training_set"],
        test_data_not_used_by_guard=True,
        test_use="Evaluation only; selection exclusively uses metadata and private validation.",
        initial_weights_sha256=problem.metadata["initial_weights_sha256"]))
    return summary


def bootstrap_mean_interval(values, seed, repeats=10000):
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return means[int(0.025 * repeats)], means[int(0.975 * repeats) - 1]


def aggregate_results(root, args):
    summaries = []
    curves = defaultdict(list)
    for seed in args.seeds:
        seed_dir = root / f"seed_{seed}"
        status = json.loads((seed_dir / "status.json").read_text())
        if status["status"] != "complete":
            raise RuntimeError(f"Seed {seed} has not completed.")
        for method in args.methods:
            summary = json.loads((seed_dir / method / "summary.json").read_text())
            summaries.append(summary)
            per_round = defaultdict(list)
            for row in load_csv(seed_dir / method / "accuracy_by_round.csv"):
                per_round[int(row["round"])].append(float(row["test_accuracy"]))
            for round_, values in per_round.items():
                curves[method, round_].append(statistics.mean(values))
    save_csv(root / "summary_by_seed.csv", summaries)
    grouped = []
    for method in args.methods:
        rows = [row for row in summaries if row["method"] == method]
        for metric in SUMMARY_METRICS:
            values = [row[metric] for row in rows if row[metric] is not None]
            lo, hi = bootstrap_mean_interval(values, stable_seed(9123, method, metric)) if values else (None, None)
            grouped.append(dict(method=method, metric=metric, n_seeds=len(values),
                mean=statistics.mean(values) if values else None,
                standard_deviation=statistics.stdev(values) if len(values) > 1 else None,
                bootstrap_mean_ci95_lower=lo, bootstrap_mean_ci95_upper=hi))
    save_csv(root / "aggregate_summary.csv", grouped)
    comparisons = [
        ("context_aware", "cached_relay"),
        ("context_aware_guard", "cached_relay_guard"),
        ("context_aware_guard", "context_aware"),
        ("cached_relay_guard", "cached_relay"),
    ]
    paired = []
    indexed = {(row["seed"], row["method"]):row for row in summaries}
    for left, right in comparisons:
        if left not in args.methods or right not in args.methods:
            continue
        for metric in SUMMARY_METRICS:
            differences = [
                indexed[seed, left][metric] - indexed[seed, right][metric]
                for seed in args.seeds
                if indexed[seed, left][metric] is not None and indexed[seed, right][metric] is not None]
            if not differences:
                continue
            lo, hi = bootstrap_mean_interval(differences, stable_seed(735, left, right, metric))
            paired.append(dict(left_method=left, right_method=right, metric=metric,
                n_pairs=len(differences), mean_difference=statistics.mean(differences),
                bootstrap_paired_ci95_lower=lo, bootstrap_paired_ci95_upper=hi,
                better_direction="lower" if metric in {
                    "total_model_bytes", "runtime_seconds", "negative_aggregation_frequency"} else "higher",
                differences_by_seed=json.dumps(dict(zip(
                    [seed for seed in args.seeds
                     if indexed[seed, left][metric] is not None and indexed[seed, right][metric] is not None],
                    differences)))))
    save_csv(root / "paired_comparisons.csv", paired)
    curve_rows = []
    for (method, round_), values in sorted(curves.items()):
        lo, hi = bootstrap_mean_interval(values, stable_seed(551, method, round_), repeats=2000)
        curve_rows.append(dict(method=method, round=round_, n_seeds=len(values),
            mean_accuracy=statistics.mean(values), ci95_lower=lo, ci95_upper=hi))
    save_csv(root / "aggregate_accuracy_curves.csv", curve_rows)
    graphs = root / "graphs"
    graphs.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for method in args.methods:
        rows = [row for row in curve_rows if row["method"] == method]
        x, y = [row["round"] for row in rows], [row["mean_accuracy"] for row in rows]
        line, = ax.plot(x, y, label=POLICIES[method]["label"])
        if len(args.seeds) > 1:
            ax.fill_between(x, [row["ci95_lower"] for row in rows],
                            [row["ci95_upper"] for row in rows], color=line.get_color(), alpha=0.13)
    ax.set(xlabel="Communication round", ylabel="Mean current-context test accuracy",
           ylim=(0, 1), title="Paired seeds, independent vehicle routes")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(graphs / "accuracy_across_seeds.png", dpi=300)
    fig.savefig(graphs / "accuracy_across_seeds.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method in args.methods:
        rows = [row for row in summaries if row["method"] == method]
        label = POLICIES[method]["label"]
        axes[0].scatter([row["total_model_bytes"] / 1e6 for row in rows],
                        [row["final_accuracy"] for row in rows], label=label)
        values = [row["mean_transition_first_3_round_accuracy"] for row in rows
                  if row["mean_transition_first_3_round_accuracy"] is not None]
        if values:
            axes[1].scatter([args.methods.index(method)] * len(values), values)
    axes[0].set(xlabel="Transmitted model weights (MB)", ylabel="Final accuracy")
    axes[0].legend(fontsize=8)
    axes[1].set(xticks=range(len(args.methods)), xticklabels=[
        POLICIES[method]["label"] for method in args.methods],
        ylabel="First-three-round destination accuracy")
    axes[1].tick_params(axis="x", labelrotation=25, labelsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(graphs / "communication_and_transition_tradeoffs.png", dpi=300)
    fig.savefig(graphs / "communication_and_transition_tradeoffs.pdf")
    plt.close(fig)
    for row in paired:
        if row["metric"] in {"final_accuracy", "mean_transition_first_3_round_accuracy", "total_model_bytes"}:
            print(f"{row['left_method']} minus {row['right_method']} | {row['metric']}: "
                  f"{row['mean_difference']:.6g} "
                  f"[{row['bootstrap_paired_ci95_lower']}, {row['bootstrap_paired_ci95_upper']}]", flush=True)


def self_test():
    from types import SimpleNamespace
    split_counts = dict(train=4, validation=2, test=2)
    clean = verify_data_splits([[0, 1], [2, 3]], [[4], [5]], [0, 1], split_counts)
    assert clean["train_validation_overlap_count"] == 0
    # Leak an image owned by another car, and separately duplicate validation
    # ownership. Both must fail even when Python assertions are disabled.
    for bad_validation in [[[4], [0]], [[4], [4]]]:
        try:
            verify_data_splits([[0, 1], [2, 3]], bad_validation, [0, 1], split_counts)
        except ValueError:
            pass
        else:
            raise AssertionError("A leaking or duplicated validation split was accepted.")
    short = generate_routes(42, 50, 4, 6, 14)
    long = generate_routes(42, 200, 4, 6, 14)
    assert short == [row for row in long if row["round"] <= 50]
    assert short != generate_routes(43, 50, 4, 6, 14)
    validate_routes(long, 200, 4)
    paths = [[row["zone"] for row in short if row["agent_id"] == f"car{agent + 1}"]
             for agent in range(4)]
    assert len({tuple(path) for path in paths}) == 4
    args = SimpleNamespace(threshold=0.55, freshness_tau=10.0)
    def item(source, city, context, round_, value=0.7):
        return dict(id=f"{source}-{round_}-{context}", source=source, city=city,
                    context=context, origin_round=round_, source_validation_accuracy=value)
    obs = dict(city="City B", context="Normal")
    incompatible = item("car2", "City B", "Rain", 9)
    compatible = item("car3", "City A", "Congestion", 8)
    assert ranked_compatible([incompatible, compatible], obs, 10, args) == [compatible]
    cache = ModelCache(False, 2, 20, 10)
    assert cache.admit(item("car2", "City A", "Rain", 9), 10, obs)[0]
    assert not cache.admit(item("car2", "City A", "Rain", 8), 10, obs)[0]
    assert cache.admit(item("car2", "City A", "Rain", 10), 10, obs)[0]
    cache.prune(30)
    assert len(cache.entries) == 0
    cached = ModelCache(False, 2, 20, 10)
    contextual = ModelCache(True, 2, 20, 10)
    for entry in [item("car1", "City A", "Normal", 1), item("car1", "City B", "Rain", 2)]:
        cached.admit(entry, 2, obs)
        contextual.admit(entry, 2, obs)
    assert len(cached.entries) == 1 and len(contextual.entries) == 2
    contextual.admit(item("car2", "City B", "Normal", 3), 3, obs)
    assert len(contextual.entries) == 2
    assert guard_passes(0.81, 0.80, 0.005)
    assert not guard_passes(0.79, 0.80, 0.005)
    assert not guard_passes(0.80, 0.80, 0.0)
    assert bootstrap_mean_interval([1, 1, 1], 42) == (1, 1)
    print("PASS: training-disjoint private validation and leakage rejection, "
          "horizon-invariant independent routes, graph movement, compatibility-first "
          "selection, source timestamps, bounded cache semantics, validation guard and paired bootstrap.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--vehicles", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=12000)
    parser.add_argument("--validation-samples", type=int, default=800)
    parser.add_argument("--test-samples", type=int, default=500)
    parser.add_argument("--dominant-fraction", type=float, default=0.76)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--cache-capacity", type=int, default=8)
    parser.add_argument("--max-staleness", type=int, default=20)
    parser.add_argument("--freshness-tau", type=float, default=10.0)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--guard-margin", type=float, default=0.005,
                        help="Fractional validation improvement; 0.005 is 0.5 percentage points.")
    parser.add_argument("--min-dwell", type=int, default=6)
    parser.add_argument("--max-dwell", type=int, default=14)
    parser.add_argument("--distance", type=float, default=1.1,
                        help="Abstract graph coordinates, not physical meters.")
    parser.add_argument("--prefetch-window", type=int, default=1)
    parser.add_argument("--routes-csv", type=Path,
                        help="Optional fixed graph-route CSV, shared across all seeds and methods.")
    parser.add_argument("--route-horizon", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--methods", nargs="+", choices=list(POLICIES), default=list(POLICIES))
    parser.add_argument("--output", type=Path, default=Path("results/context_cache_next"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--download", action="store_true",
                        help="Permit downloading MNIST if it is not already cached.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip complete seeds and restart incomplete seeds; not optimizer-state resume.")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.local_epochs, args.cache_capacity, args.max_staleness,
           args.batch_size, args.min_dwell, args.threads, args.log_every) <= 0:
        parser.error("Round, cache, age, epoch, dwell, thread and batch counts must be positive.")
    if args.vehicles < 2 or args.vehicles > 10:
        parser.error("--vehicles must be between 2 and 10.")
    if args.max_dwell < args.min_dwell or (args.min_dwell < 4 and not args.self_test):
        parser.error("Dwell bounds must be ordered and at least four rounds for complete transition windows.")
    if not 0 < args.dominant_fraction < 1 or not 0 <= args.threshold <= 1:
        parser.error("Invalid dominant fraction or compatibility threshold.")
    if args.guard_margin < 0 or args.distance < 0 or args.prefetch_window < 0:
        parser.error("Guard margin, range and prefetch window cannot be negative.")
    if args.freshness_tau <= 0 or args.lr <= 0:
        parser.error("Freshness decay and learning rate must be positive.")
    if args.train_samples % 10 or args.test_samples % 10:
        parser.error("Training and test counts must be multiples of ten.")
    if args.validation_samples % (10 * args.vehicles):
        parser.error("Validation count must be divisible by ten times the number of vehicles.")
    if args.train_samples < 10 * args.vehicles or args.validation_samples < 10 * args.vehicles or args.test_samples < 10:
        parser.error("Sample budgets are too small.")
    if args.train_samples + args.validation_samples > 60000 or args.test_samples > 10000:
        parser.error("Requested sample budgets exceed MNIST populations.")
    if (args.train_samples // 10 - int(args.train_samples // 10 * args.dominant_fraction)) < args.vehicles - 1:
        parser.error("Increase training samples so every minority agent receives each digit.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("Seeds and method names must be unique.")
    return args


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    root = workspace_root()
    data_dir = find_data_dir(root, args.data_dir)
    if args.preflight:
        load_backend()
        model = make_model()
        assert tuple(model(torch.zeros(1, 1, 28, 28)).shape) == (1, 10)
        print(f"PASS: Python {platform.python_version()}, PyTorch {torch.__version__}, "
              f"model parameters={sum(p.numel() for p in model.parameters())}, data={data_dir}")
        return
    output = args.output if args.output.is_absolute() else root / args.output
    configuration = {key:str(value) if isinstance(value, Path) else value
                     for key,value in vars(args).items()
                     if key not in {"resume", "self_test", "preflight", "plan_only"}}
    configuration.update(version=VERSION, data_dir=str(data_dir),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline_reference="https://ojs.aaai.org/index.php/AAAI/article/view/35429",
        protocol_note="Cached-DFL mechanism adaptation; common Adam, synthetic contexts and graph mobility.",
        cache_definition="Baseline: one newest model per original source; aware: source/city/context entries.",
        aggregation="Sample-count weighting for every policy; one contribution per source.",
        guard_data="Private, training-disjoint labeled validation, usable only in the observed context.",
        prefetch_information="Known next route zone, no future labeled validation or held-out test information.",
        primary_metric="mean_transition_first_3_round_accuracy",
        confidence_intervals="Paired-seed percentile bootstrap; exploratory with five seeds.",
        communication_scope="Float32 weights only; no metadata, radio headers, loss or retransmissions.",
        network_scope="Python simulation; no NetSim or physical-device measurements.")
    config_path = output / "config.json"
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"{output} already contains results; choose a new --output or use --resume.")
        if not config_path.exists() or json.loads(config_path.read_text()) != configuration:
            raise ValueError("Resume requires identical code, parameters and data paths.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(config_path, configuration)
    save_json(output / "status.json", dict(status="planned" if args.plan_only else "starting"))
    if args.routes_csv:
        route_bytes = args.routes_csv.read_bytes()
        save_json(output / "supplied_routes.json", dict(
            path=str(args.routes_csv.resolve()), sha256=hashlib.sha256(route_bytes).hexdigest()))
    for seed in args.seeds:
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        route_path = seed_dir / "vehicle_routes.csv"
        generated = (load_csv(args.routes_csv) if args.routes_csv else
                     generate_routes(seed, max(args.rounds, args.route_horizon), args.vehicles,
                                     args.min_dwell, args.max_dwell))
        route_table = validate_routes(generated, args.rounds, args.vehicles)
        if route_path.exists():
            old_rows = load_csv(route_path)
            if validate_routes(old_rows, args.rounds, args.vehicles) != route_table:
                raise ValueError("Existing frozen route file differs from the current route configuration.")
        else:
            save_csv(route_path, generated)
        save_json(seed_dir / "route_manifest.json", dict(seed=seed,
            sha256=hashlib.sha256(route_path.read_bytes()).hexdigest(),
            route_rng="Independent per vehicle; no forced mirror or backtrack.",
            rows=len(generated), graph=ZONES, adjacency=ADJ))
        if args.plan_only:
            print(f"Saved frozen routes: {route_path}")
    if args.plan_only:
        return
    load_backend()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    save_json(output / "dependencies.json", dict(
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
        platform=platform.platform(), device=args.device))
    started = time.perf_counter()
    try:
        for seed in args.seeds:
            seed_dir = output / f"seed_{seed}"
            status_path = seed_dir / "status.json"
            if args.resume and status_path.exists() and json.loads(status_path.read_text())["status"] == "complete":
                print(f"Skipping complete seed {seed}", flush=True)
                continue
            save_json(status_path, dict(status="running", seed=seed))
            save_json(output / "status.json", dict(status="running", seed=seed))
            torch.manual_seed(stable_seed(seed, "initial_model"))
            np.random.seed(stable_seed(seed, "global_numpy"))
            problem = LearningProblem(args, seed, seed_dir, data_dir)
            route = validate_routes(load_csv(seed_dir / "vehicle_routes.csv"), args.rounds, args.vehicles)
            for method in args.methods:
                save_json(status_path, dict(status="running", seed=seed, method=method))
                torch.manual_seed(stable_seed(seed, "method_stochastic_ops"))
                run_method(problem, args, method, route, seed_dir)
            save_json(status_path, dict(status="complete", seed=seed))
        aggregate_results(output, args)
        save_json(output / "status.json", dict(status="complete",
            seconds=time.perf_counter() - started, seeds=args.seeds, methods=args.methods))
        print(f"Completed. Results: {output}", flush=True)
    except Exception as error:
        failure = dict(status="failed", error_type=type(error).__name__, error=str(error))
        save_json(output / "status.json", failure)
        if "status_path" in locals():
            save_json(status_path, failure)
        (output / "failure_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
