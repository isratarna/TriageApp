"""Command line: python -m triage <command> ... (README lists the workflow in order)."""
import argparse
import json
import os
import sys

import yaml

from . import data
from .config import CONFIG_DIR, ConfigError, load_params, load_registry

SMOKE_TURNS = [  # synthetic sentence from run.py (no patient data)
    {"i": 0, "speaker": "HW", "text": "আসসালামু আলাইকুম, বাচ্চার কী সমস্যা?"},
    {"i": 1, "speaker": "CG", "text": "আমার বাচ্চার তিন দিন ধরে জ্বর, আজকে গায়ে লাল লাল দানা উঠেছে, চোখও লাল।"},
]


def prompts():
    return yaml.safe_load((CONFIG_DIR / "prompts.yaml").read_text(encoding="utf-8"))


def analysis():
    return load_params(CONFIG_DIR / "analysis.yaml")


def show(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def smoke(a):
    from .adapters import Jev, Laya, LLMTriage, ModelExtractor
    if a.backend in ("laya", "jev"):
        backend = Laya(device=a.device) if a.backend == "laya" else Jev(via=a.via)
        readings, records = ModelExtractor(backend, load_registry(), prompts()["extraction"]).read(
            SMOKE_TURNS, ["rash", "red_eyes", "cough", "fever", "fever_days"])
        out = {"readings": readings}
    else:
        provider, model = a.backend.split(":", 1)
        decision, escalate, record = LLMTriage(provider, model, prompts()["llm_baseline"]).decide(SMOKE_TURNS)
        out, records = {"decision": decision.__dict__, "escalate": escalate}, [record]
    out["calls"] = [{k: r.get(k) for k in ("backend", "model_version", "input_tokens", "state_tokens", "latency_ms",
                                           "load_ms", "cost_usd", "context_truncated", "cache_hit")} for r in records]
    show(out)


def card_template(a):
    show(data.card_template(load_registry()))


def validate_cards(a):
    reg, bad = load_registry(), 0
    for path in a.paths or sorted(data.CARDS.glob("*.json")):
        errors = data.validate_card(data.read_json(path), reg)
        bad += bool(errors)
        print(f"{'FAIL' if errors else 'ok  '} {path}" + "".join(f"\n      {e}" for e in errors))
    for path in sorted(data.DIALOGUES.glob("*.json")):
        d = data.read_json(path)
        errors = data.validate_dialogue(d)
        card_file = data.CARDS / f"{d['card_id']}.json"
        if d["source"] == "synthetic" and card_file.exists() and \
                d["generator"].get("card_sha256") != data.sha256_json(data.read_json(card_file)):
            errors.append("card changed after this dialogue was generated")
        bad += bool(errors)
        if errors:
            print(f"FAIL {path}" + "".join(f"\n      {e}" for e in errors))
    return 1 if bad else 0


def split(a):
    p = analysis()
    cards = data.load_cards(approved_only=not a.include_pending)
    assignment = data.make_splits(cards, p["split_fractions"], p["seed"])
    data.save_splits(assignment, p["split_fractions"], p["seed"])
    show({s: sum(v == s for v in assignment.values()) for s in p["split_fractions"]})


def lock_test(a):
    lock = data.lock_test()
    print(f"test set locked: {len(lock['files'])} files, sha256 {lock['lock_sha256']}")


def generate(a):
    reg, pr = load_registry(), prompts()
    cards = data.load_cards(approved_only=not a.include_pending)
    llm = {"provider": a.provider, "model": a.model, "effort": a.effort}
    for cid in a.cards or sorted(cards):
        errors = data.validate_card(cards[cid], reg)
        if errors:
            print(f"skip {cid}: invalid card {errors}")
            continue
        for variant in a.variants:
            for seed in a.seeds:
                path = data.DIALOGUES / f"{cid}__{variant}__s{seed}.json"
                if path.exists():
                    continue
                data.write_json(path, data.generate_dialogue(cards[cid], reg, pr, variant, seed, llm))
                print(f"wrote {path}")


def export_labels(a):
    split_of = data.split_of()
    ds = [d for d in map(data.read_json, sorted(data.DIALOGUES.glob("*.json")))
          if not a.splits or split_of.get(data.unit_key(d)) in a.splits]
    for p in data.export_labels(ds, load_registry(), a.out):
        print(f"wrote {p}")


def compare_labels(a):
    kappa, _, _ = data.compare_labels(a.a, a.b, load_registry(), a.out)
    show({"kappa": kappa, "disagreements": f"{a.out}/disagreements.csv"})


def build_gold(a):
    reg = load_registry()
    _, la, lb = data.compare_labels(a.a, a.b, reg, a.out)
    gold = data.build_gold(la, lb, a.adjudicated, reg)
    print(f"gold labels written for {len(gold)} dialogues in {data.GOLD}")


def transcribe(a):
    from .asr import load_model, transcribe_call
    d = transcribe_call(a.id, {"HW": a.hw, "CG": a.cg}, a.variant, load_model(a.device), a.card)
    data.write_json(data.DATA / "real" / f"{a.id}.json", d)
    print(f"wrote data/real/{a.id}.json: de-identify it, set deidentified/deidentified_by, then move it to "
          "data/dialogues/")


def live(a):
    from .live import serve
    serve(port=a.port, use_laya=not a.no_laya, rate_per_minute=a.rate, open_browser=a.open,
          laya_checkpoint=a.laya_checkpoint, bert_checkpoint=a.bert_checkpoint, host=a.host, lan=a.lan)


def bench(a):
    from .bench import run as run_bench
    out, manifest, metrics = run_bench(a.readers, a.set, a.conditions, a.name, a.seed, a.bootstrap, a.max_calls,
                                       a.max_cost, a.offline, a.fit, checkpoint=a.checkpoint)
    for key, m in metrics.items():
        acc = m.get("accuracy_ci", {})
        print(f"{key:40s} accuracy {acc.get('estimate', float('nan')):.3f} {acc.get('ci95')}  "
              f"false-absent {m.get('false_absent_rate')}  cost ${m['engineering']['cost_usd']:.5f}")
    if manifest["stopped"]:
        print(f"stopped early: {manifest['stopped']}")
    print(f"report: {out / 'report.md'}")


def synth_cmd(a):
    from . import synth
    show(synth.write(a.train, a.dev, a.test, a.seed))


def gen_pool_cmd(a):
    from .gen_pool import PATTERNS, PATTERNS_V2, PATTERNS_V3, PATTERNS_V4, run as run_gen
    patterns = {"1": PATTERNS, "2": PATTERNS_V2, "3": PATTERNS_V3, "hardneg": PATTERNS_V4, "long": ("long",), "denial": ()}
    if (a.round == "denial") != bool(a.twins_of):
        raise ConfigError("--round denial and --twins-of go together")
    run_gen(a.n, a.seed, a.out, a.cap_usd, a.workers, patterns=patterns[a.round], twins_of=a.twins_of)


def gen_judge_cmd(a):
    from .gen_pool import judge_run
    judge_run(a.calls, a.out, tuple(a.judges), a.cap_usd, a.workers)


def finetune_cmd(a):
    from .finetune import run as run_ft
    m = run_ft(a.base, a.out, a.epochs, a.batch, a.grad_accum, a.lr_encoder, a.lr_head, a.rl_weight, a.device,
               a.subfolder, a.max_steps, a.train_limit, a.smart_share, a.half,
               tiny={"hidden": a.tiny_hidden, "layers": a.tiny_layers, "heads": max(1, a.tiny_hidden // 64)},
               amp=a.amp, extra_calls=a.extra_calls, extra_limit=a.extra_limit, holdout=tuple(a.holdout_findings or ()), **({"seed": a.seed} if a.seed is not None else {}))
    print(f"dev accuracy {m['dev_calibrated']['accuracy']:.4f}, temperature {m['temperature']:.3f}; "
          f"evaluate with: python -m triage bench --readers laya-ft laya-ft-smart --checkpoint {a.out}")


def bert_train_cmd(a):
    from .bert_baseline import train
    train(a.base, a.out, a.epochs, a.batch, a.lr_encoder, a.lr_head, a.seed, a.extra_calls,
          max_len=a.max_len, max_steps=a.max_steps, train_limit=a.train_limit, numbers=a.numbers, device=a.device)


def run(a):
    from .experiment import run as run_experiment
    print(f"report: {run_experiment(a.experiment)}")


def calibrate(a):
    from .experiment import calibrate as fit
    show(fit(a.run))


def asr_roundtrip(a):
    from .roundtrip import run as run_roundtrip
    run_roundtrip(a.set, a.engines, a.voices, a.channels, [b == "on" for b in a.bias], a.name, a.workers, a.batch)


def load_dotenv(path=CONFIG_DIR.parent / ".env"):
    """KEY=VALUE lines from the gitignored .env. They override the environment: a stale key set
    machine-wide (an old OPENROUTER_API_KEY, rejected with HTTP 401) must not shadow the project's."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.lstrip().startswith("#"):
                os.environ[key.strip()] = value.split(" #")[0].strip()


def main(argv=None):
    load_dotenv()
    ap = argparse.ArgumentParser(prog="python -m triage")
    sub = ap.add_subparsers(dest="command", required=True)

    def cmd(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        return p

    p = cmd("smoke", smoke, "one real call to a backend on a synthetic sentence")
    p.add_argument("backend", help="laya | jev | anthropic:<model> | openai:<model>")
    p.add_argument("--device", default="cpu")
    p.add_argument("--via", default="typesafe", choices=["typesafe", "openrouter"], help="route for jev")
    cmd("card-template", card_template, "print a blank case card for clinicians")
    p = cmd("validate-cards", validate_cards, "validate case cards and dialogues")
    p.add_argument("paths", nargs="*")
    p = cmd("split", split, "assign case cards to splits (by card)")
    p.add_argument("--include-pending", action="store_true", help="dev only: include cards not yet APPROVED")
    cmd("lock-test", lock_test, "hash and lock the test set (before any tuning)")
    p = cmd("generate", generate, "generate synthetic dialogues from case cards")
    p.add_argument("--provider", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--effort")
    p.add_argument("--variants", nargs="+", default=["bangla", "banglish", "codemixed"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--cards", nargs="*")
    p.add_argument("--include-pending", action="store_true")
    p = cmd("export-labels", export_labels, "blank labeling sheets for two clinicians")
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="*")
    p = cmd("compare-labels", compare_labels, "Cohen's kappa per finding + disagreement sheet")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--out", required=True)
    p = cmd("build-gold", build_gold, "gold labels from two sheets + adjudicated disagreements")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("adjudicated")
    p.add_argument("--out", required=True)
    p = cmd("transcribe", transcribe, "ASR of a role-played call (one audio file per speaker)")
    for arg in ("--id", "--hw", "--cg"):
        p.add_argument(arg, required=True)
    p.add_argument("--variant", default="bangla")
    p.add_argument("--card")
    p.add_argument("--device", default="cpu")
    p = cmd("live", live, "live testing page: Bangla speech -> real-time finding scores (localhost only)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-laya", action="store_true", help="do not load the local Laya model")
    p.add_argument("--rate", type=int, default=60, help="max scoring requests per minute")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument("--laya-checkpoint", help="fine-tuned Laya directory (default: TRIAGE_LAYA_CHECKPOINT or base Laya)")
    p.add_argument("--bert-checkpoint", help="fine-tuned plain encoder directory, e.g. mmBERT-small "
                                             "(default: TRIAGE_BERT_CHECKPOINT or none)")
    p.add_argument("--host", default="127.0.0.1", help="bind address; keep loopback outside a container")
    p.add_argument("--lan", action="store_true", help="two-person call on the same Wi-Fi: serve HTTPS on this "
                                                       "laptop's Wi-Fi address too (self-signed certificate)")
    p = cmd("asr-roundtrip", asr_roundtrip, "TTS -> STT round trip of a set's caregiver lines (WER, confusions)")
    p.add_argument("--set", default="scripts", choices=["probe", "probe-v1", "probe-v3", "scripts", "all"])
    p.add_argument("--engines", nargs="+", default=["groq-whisper-v3", "gemini-transcribe"])
    p.add_argument("--voices", nargs="+", default=["gemini-3.8-flash-lite-tts:Kore"],
                   help="<tts model>:<voice>; each Gemini TTS model has ~10 free requests per day")
    p.add_argument("--batch", type=int, default=12, help="caregiver lines per TTS request")
    p.add_argument("--channels", nargs="+", default=["clean", "phone"], choices=["clean", "phone"])
    p.add_argument("--bias", nargs="+", default=["off", "on"], choices=["off", "on"], help="domain vocabulary biasing")
    p.add_argument("--name")
    p.add_argument("--workers", type=int, default=4)
    p = cmd("bench", bench, "reader benchmark on the probe set / scripts (development diagnostic)")
    p.add_argument("--readers", nargs="+", default=["lexical"],
                   help="lexical | laya | laya-smart | jev | jev-smart, options like laya-smart:w=0.5,rotate=0")
    p.add_argument("--set", default="probe", choices=["probe", "probe-v1", "probe-v3", "scripts", "all", "synth-test", "synth-dev", "gen-dev",
                                                              "real-dev-a", "real-dev-b", "real-test", "real-test-human"])
    p.add_argument("--conditions", nargs="+", default=["clean"], help="clean | asr-<rate>, e.g. asr-0.15")
    p.add_argument("--name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--max-calls", type=int, default=80, help="new (uncached) remote calls per reader")
    p.add_argument("--max-cost", type=float, default=0.05, help="USD per remote reader")
    p.add_argument("--offline", action="store_true", help="replay cached calls only")
    p.add_argument("--fit", action="store_true", help="fit fusion weights (training data only)")
    p.add_argument("--checkpoint", help="fine-tuned Laya directory for laya-ft / laya-ft-smart")
    p = cmd("synth", synth_cmd, "generate the synthetic labelled training calls (data/synth/)")
    p.add_argument("--train", type=int, default=6000)
    p.add_argument("--dev", type=int, default=600)
    p.add_argument("--test", type=int, default=1200)
    p.add_argument("--seed", type=int, default=0)
    p = cmd("finetune", finetune_cmd, "fine-tune a Laya checkpoint on the synthetic calls, calibrate, export")
    p.add_argument("--base", default="convaiinnovations/laya",
                   help="a Laya checkpoint directory, a hub id, or 'tiny' (small model from scratch, CPU check)")
    p.add_argument("--subfolder", default=None, help="e.g. multilingual for convaiinnovations/laya")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr-encoder", type=float)
    p.add_argument("--lr-head", type=float)
    p.add_argument("--rl-weight", type=float, default=1.0, help="Laya RLCD term; 0 = cross-entropy only")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--train-limit", type=int, help="use only the first N training calls")
    p.add_argument("--smart-share", type=float, default=0.5, help="share of calls in the smart-reader format")
    p.add_argument("--half", action="store_true", help="save fp16 weights (GPU serving)")
    p.add_argument("--amp", action="store_true", help="mixed precision on CUDA: bf16 on Ampere+, fp16 on T4")
    p.add_argument("--seed", type=int, help="training seed (batch order, dropout); data is fixed. Default 20261001")
    p.add_argument("--extra-calls", nargs="*", default=[], help="gen-pool calls.jsonl files, added to the template calls by their split")
    p.add_argument("--extra-limit", type=int, help="use only the first N training calls of --extra-calls (nested learning curve)")
    p.add_argument("--holdout-findings", nargs="*", help="T20: findings removed from training and dev items")
    p.add_argument("--tiny-hidden", type=int, default=256, help="--base tiny only")
    p.add_argument("--tiny-layers", type=int, default=4, help="--base tiny only")
    p = cmd("bert-train", bert_train_cmd, "T5b baseline: plain encoder classifier on the same training calls")
    p.add_argument("--base", required=True, help="e.g. csebuetnlp/banglabert, FacebookAI/xlm-roberta-base")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=512, help="input tokens kept (end of the call); mmBERT: up to 8192")
    p.add_argument("--numbers", action="store_true", help="also train the number answers (age, fever days, doses, breaths)")
    p.add_argument("--lr-encoder", type=float, default=3e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20261001)
    p.add_argument("--extra-calls", nargs="*", default=[])
    p.add_argument("--max-steps", type=int)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--device", default="auto")
    p = cmd("gen-pool", gen_pool_cmd, "LLM-written training calls from sampled specifications (Azure OpenAI)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="directory; calls.jsonl and rejects.jsonl are appended (resumable)")
    p.add_argument("--cap-usd", type=float, default=30.0, help="total spend cap shared by all gen-pool runs")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--round", default="1", choices=["1", "2", "3", "hardneg", "long", "denial"],
                   help="2, 3, hardneg, long: patterns aimed at real-call errors (PATTERNS_V2 to V4); denial: denial twins")
    p.add_argument("--twins-of", nargs="+", help="--round denial: the pool files whose training calls get a denied twin")
    p = cmd("gen-judge", gen_judge_cmd, "cross-family label check of gen-pool calls; keeps calls the judge agrees with")
    p.add_argument("calls")
    p.add_argument("--out", required=True)
    p.add_argument("--judges", nargs="+", default=["gemini-3.5-flash-lite", "llama33"])
    p.add_argument("--cap-usd", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=4)
    p = cmd("run", run, "run an experiment and write its report")
    p.add_argument("experiment")
    p = cmd("calibrate", calibrate, "fit temperatures on the calibration split of a run")
    p.add_argument("run")
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except (ConfigError, RuntimeError, PermissionError) as e:  # expected stops: say why, no traceback
        print(f"stopped: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
