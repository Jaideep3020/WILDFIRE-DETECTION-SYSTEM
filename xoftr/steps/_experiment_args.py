"""Shared command-line options for the single-experiment steps (05, 06, 07)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wildfire import study
from wildfire.common import BACKBONES, MODEL_NAMES, REGISTRATION_METHODS


def add_experiment_args(parser):
    g = parser.add_argument_group("experiment (defaults come from the config file)")
    g.add_argument("--model", choices=MODEL_NAMES)
    g.add_argument("--backbone", choices=BACKBONES)
    g.add_argument("--registration", choices=REGISTRATION_METHODS)
    g.add_argument("--xoftr-weights", choices=["pretrained", "finetuned"])
    g.add_argument("--matching-clahe", action="store_true", help="CLAHE on the matching inputs")
    g.add_argument("--thermal-repr", choices=["color", "gray_clahe"])
    g.add_argument("--thermal-dropout", type=float)
    g.add_argument("--rgb-corruption", type=float, help="probability of RGB corruption augmentation")
    g.add_argument("--batch-size", type=int)
    g.add_argument("--epochs", type=int)


def overrides_from_args(args):
    mapping = {"model": "model.name", "backbone": "model.backbone", "registration": "registration.method",
               "xoftr_weights": "registration.weights", "thermal_repr": "data.thermal_repr",
               "thermal_dropout": "training.thermal_dropout", "rgb_corruption": "training.rgb_corruption_probability",
               "batch_size": "training.batch_size", "epochs": "training.epochs"}
    overrides = {dotted: getattr(args, key) for key, dotted in mapping.items() if getattr(args, key) is not None}
    if args.matching_clahe:
        overrides["registration.clahe"] = True
    return overrides


def build(parser_doc, default_split="graminoid", extra=None):
    parser = study.common_parser(parser_doc, default_split=default_split)
    add_experiment_args(parser)
    if extra:
        extra(parser)
    args = parser.parse_args()
    base = study.load_base(args)
    splits = study.split_list(args.split)
    return args, base, splits, overrides_from_args(args)
