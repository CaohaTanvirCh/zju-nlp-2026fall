"""Dataset loading and Jev prompt construction for BANKING77, BoolQ, PPL probe, and Agent Routing."""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Dict, List, Optional, Sequence, Tuple

from config import DATA_CACHE_DIR


BANKING77_LABELS: List[str] = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]


@dataclass
class BankingSample:
    sample_id: str
    text: str
    label_id: int
    label_name: str


@dataclass
class BoolQSample:
    sample_id: str
    question: str
    passage: str
    label_id: int  # 0: False (No), 1: True (Yes)


GENERAL_PPL_TEXTS: List[str] = [
    (
        "The European Central Bank noted in its quarterly economic bulletin that household "
        "savings rates have remained resilient across several member states despite shifting "
        "energy prices and tighter credit conditions over the past two years."
    ),
    (
        "Natural language processing systems have evolved from rule-based grammars and statistical "
        "n-gram models toward large pretrained transformer architectures capable of few-shot reasoning "
        "and structured probabilistic decision making."
    ),
    (
        "In astronomy, the transit method detects distant exoplanets by measuring periodic dips in "
        "the observed brightness of a host star when an orbiting planet passes directly across its disk."
    ),
    (
        "Public transit networks rely on synchronized scheduling, real-time telemetry, and clear "
        "wayfinding signage so daily commuters can transfer reliably between rail and bus corridors."
    ),
    (
        "Modern software teams combine automated unit tests, reproducible dependency lockfiles, "
        "and staged canary deployments to catch regressions before rolling changes out to all users."
    ),
    (
        "Marine biologists studying coral reefs monitor ocean temperature anomalies alongside water "
        "alkalinity because prolonged heat stress can disrupt symbiotic algae inside coral tissue."
    ),
    (
        "Classical probability calibration evaluates whether a classifier's predicted confidence aligns "
        "with its empirical accuracy across reliability bins, commonly measured via expected calibration error."
    ),
    (
        "During winter expeditions, meteorologists calibrate barometers and anemometers at high-altitude "
        "weather stations to record wind shear and sudden drops in atmospheric pressure."
    ),
]


# 12 coarse-grained customer service API tools mapped from BANKING77 intents (BONUS Agent Routing)
AGENT_TOOLS: List[Tuple[str, str]] = [
    ("card_activation_and_linking", "Activate new cards, link physical/virtual cards, check spare or disposable cards"),
    ("card_logistics_tracker", "Track card arrival, delivery estimates, and physical card ordering"),
    ("card_security_freeze", "Freeze lost/stolen/compromised cards or phones, handle swallowed cards"),
    ("card_troubleshooting", "Fix card not working, contactless failure, virtual card issues, acceptance"),
    ("pin_and_passcode_service", "Change PIN, unblock PIN, recover forgotten passcode"),
    ("fx_and_currency_service", "Check exchange rates, FX charges, fiat currency support, wrong FX rates"),
    ("topup_management", "Process top-ups, automatic top-up, top-up limits, failed/pending/reverted top-ups"),
    ("transfer_operations", "Track transfers, cancel transfers, declined/failed/pending transfers, beneficiaries"),
    ("cash_and_atm_support", "ATM support, cash withdrawal charges, wrong cash amount, declined cash"),
    ("refund_and_disputes", "Request refunds, unrecognized payments/withdrawals, double charges, extra fees"),
    ("identity_verification", "Verify identity, source of funds, verification failures, personal details"),
    ("account_policy_and_info", "Age limit, country support, terminate account, Visa/Mastercard, balance updates"),
]

# Explicit mapping from each BANKING77 label to one of the 12 tool indices (0..11)
_LABEL_TO_TOOL_NAME: Dict[str, str] = {
    "activate_my_card": "card_activation_and_linking",
    "age_limit": "account_policy_and_info",
    "apple_pay_or_google_pay": "card_activation_and_linking",
    "atm_support": "cash_and_atm_support",
    "automatic_top_up": "topup_management",
    "balance_not_updated_after_bank_transfer": "account_policy_and_info",
    "balance_not_updated_after_cheque_or_cash_deposit": "account_policy_and_info",
    "beneficiary_not_allowed": "transfer_operations",
    "cancel_transfer": "transfer_operations",
    "card_about_to_expire": "card_logistics_tracker",
    "card_acceptance": "card_troubleshooting",
    "card_arrival": "card_logistics_tracker",
    "card_delivery_estimate": "card_logistics_tracker",
    "card_linking": "card_activation_and_linking",
    "card_not_working": "card_troubleshooting",
    "card_payment_fee_charged": "refund_and_disputes",
    "card_payment_not_recognised": "refund_and_disputes",
    "card_payment_wrong_exchange_rate": "fx_and_currency_service",
    "card_swallowed": "card_security_freeze",
    "cash_withdrawal_charge": "cash_and_atm_support",
    "cash_withdrawal_not_recognised": "refund_and_disputes",
    "change_pin": "pin_and_passcode_service",
    "compromised_card": "card_security_freeze",
    "contactless_not_working": "card_troubleshooting",
    "country_support": "account_policy_and_info",
    "declined_card_payment": "card_troubleshooting",
    "declined_cash_withdrawal": "cash_and_atm_support",
    "declined_transfer": "transfer_operations",
    "direct_debit_payment_not_recognised": "refund_and_disputes",
    "disposable_card_limits": "card_activation_and_linking",
    "edit_personal_details": "identity_verification",
    "exchange_charge": "fx_and_currency_service",
    "exchange_rate": "fx_and_currency_service",
    "exchange_via_app": "fx_and_currency_service",
    "extra_charge_on_statement": "refund_and_disputes",
    "failed_transfer": "transfer_operations",
    "fiat_currency_support": "fx_and_currency_service",
    "get_disposable_virtual_card": "card_activation_and_linking",
    "get_physical_card": "card_logistics_tracker",
    "getting_spare_card": "card_activation_and_linking",
    "getting_virtual_card": "card_activation_and_linking",
    "lost_or_stolen_card": "card_security_freeze",
    "lost_or_stolen_phone": "card_security_freeze",
    "order_physical_card": "card_logistics_tracker",
    "passcode_forgotten": "pin_and_passcode_service",
    "pending_card_payment": "refund_and_disputes",
    "pending_cash_withdrawal": "cash_and_atm_support",
    "pending_top_up": "topup_management",
    "pending_transfer": "transfer_operations",
    "pin_blocked": "pin_and_passcode_service",
    "receiving_money": "transfer_operations",
    "Refund_not_showing_up": "refund_and_disputes",
    "request_refund": "refund_and_disputes",
    "reverted_card_payment?": "refund_and_disputes",
    "supported_cards_and_currencies": "fx_and_currency_service",
    "terminate_account": "account_policy_and_info",
    "top_up_by_bank_transfer_charge": "topup_management",
    "top_up_by_card_charge": "topup_management",
    "top_up_by_cash_or_cheque": "topup_management",
    "top_up_failed": "topup_management",
    "top_up_limits": "topup_management",
    "top_up_reverted": "topup_management",
    "topping_up_by_card": "topup_management",
    "transaction_charged_twice": "refund_and_disputes",
    "transfer_fee_charged": "transfer_operations",
    "transfer_into_account": "transfer_operations",
    "transfer_not_received_by_recipient": "transfer_operations",
    "transfer_timing": "transfer_operations",
    "unable_to_verify_identity": "identity_verification",
    "verify_my_identity": "identity_verification",
    "verify_source_of_funds": "identity_verification",
    "verify_top_up": "topup_management",
    "virtual_card_not_working": "card_troubleshooting",
    "visa_or_mastercard": "account_policy_and_info",
    "why_verify_identity": "identity_verification",
    "wrong_amount_of_cash_received": "cash_and_atm_support",
    "wrong_exchange_rate_for_cash_withdrawal": "fx_and_currency_service",
}

_TOOL_NAME_TO_ID: Dict[str, int] = {name: idx for idx, (name, _) in enumerate(AGENT_TOOLS)}
BANKING77_TO_TOOL_ID: Dict[int, int] = {
    cid: _TOOL_NAME_TO_ID[_LABEL_TO_TOOL_NAME[lbl]]
    for cid, lbl in enumerate(BANKING77_LABELS)
}


def load_banking77_splits(
    val_size: int = 1000,
    seed: int = 42,
    cache_dir: Path = DATA_CACHE_DIR,
) -> Tuple[List[BankingSample], List[BankingSample], List[BankingSample], List[str]]:
    """Load official BANKING77 (10,003 train -> 9,003 train + 1,000 val; 3,080 test)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"banking77_splits_val{val_size}_seed{seed}.json"
    if local_file.exists():
        raw = json.loads(local_file.read_text(encoding="utf-8"))
        return (
            [BankingSample(**r) for r in raw["train"]],
            [BankingSample(**r) for r in raw["val"]],
            [BankingSample(**r) for r in raw["test"]],
            raw["labels"],
        )

    from datasets import load_dataset

    ds = None
    for kwargs in (
        {"path": "PolyAI/banking77", "revision": "refs/convert/parquet"},
        {"path": "mteb/banking77"},
        {"path": "SetFit/banking77"},
        {"path": "PolyAI/banking77"},
    ):
        try:
            ds = load_dataset(**kwargs)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Unable to load BANKING77 dataset from HuggingFace.")

    train_rows = ds["train"]
    test_rows = ds["test"]

    # Determine label names safely across mirrors
    if hasattr(train_rows.features.get("label"), "names") and train_rows.features["label"].names:
        labels = list(train_rows.features["label"].names)
    else:
        labels = list(BANKING77_LABELS)

    # Stratified split on train_rows
    by_class: Dict[int, List[int]] = {c: [] for c in range(len(labels))}
    for i, row in enumerate(train_rows):
        by_class[int(row["label"])].append(i)

    rng = random.Random(seed)
    val_indices_set = set()
    total_train = len(train_rows)
    # Allocate stratified counts summing to exact val_size
    quotas: Dict[int, int] = {}
    remainders: List[Tuple[float, int]] = []
    for c, idxs in by_class.items():
        exact = len(idxs) * val_size / total_train
        q = int(exact)
        quotas[c] = q
        remainders.append((exact - q, c))
    shortfall = val_size - sum(quotas.values())
    remainders.sort(reverse=True)
    for _, c in remainders[:shortfall]:
        quotas[c] += 1

    for c, idxs in by_class.items():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        val_indices_set.update(shuffled[: quotas[c]])

    train_out: List[BankingSample] = []
    val_out: List[BankingSample] = []
    for i, row in enumerate(train_rows):
        lid = int(row["label"])
        sample = BankingSample(
            sample_id=f"tr_{i}",
            text=str(row["text"]).strip(),
            label_id=lid,
            label_name=labels[lid],
        )
        if i in val_indices_set:
            val_out.append(sample)
        else:
            train_out.append(sample)

    test_out = [
        BankingSample(
            sample_id=f"te_{i}",
            text=str(row["text"]).strip(),
            label_id=int(row["label"]),
            label_name=labels[int(row["label"])],
        )
        for i, row in enumerate(test_rows)
    ]

    local_file.write_text(
        json.dumps(
            {
                "labels": labels,
                "train": [s.__dict__ for s in train_out],
                "val": [s.__dict__ for s in val_out],
                "test": [s.__dict__ for s in test_out],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return train_out, val_out, test_out, labels


def load_boolq_val(limit: int = 500, cache_dir: Path = DATA_CACHE_DIR) -> List[BoolQSample]:
    """Load google/boolq validation split for cross-task transfer evaluation."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_file = cache_dir / f"boolq_val_{limit}.json"
    if local_file.exists():
        raw = json.loads(local_file.read_text(encoding="utf-8"))
        return [BoolQSample(**r) for r in raw]

    from datasets import load_dataset

    ds = load_dataset("google/boolq", split="validation")
    out: List[BoolQSample] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        out.append(
            BoolQSample(
                sample_id=f"boolq_{i}",
                question=str(row["question"]).strip(),
                passage=str(row["passage"]).strip()[:900],
                label_id=1 if bool(row["answer"]) else 0,
            )
        )
    local_file.write_text(
        json.dumps([s.__dict__ for s in out], ensure_ascii=False), encoding="utf-8"
    )
    return out


def build_shared_prefix_text(
    labels: Sequence[str],
    permutation: Optional[Sequence[int]] = None,
) -> str:
    """Shared system + 77-candidate catalog prefix with Qwen3 non-thinking chat template.

    If `permutation` is given, slot `slot_idx` displays `labels[permutation[slot_idx]]`.
    """
    order = list(permutation) if permutation is not None else list(range(len(labels)))
    catalog_lines = [f"[{slot:02d}] {labels[orig_id]}" for slot, orig_id in enumerate(order)]
    catalog = "\n".join(catalog_lines)
    return (
        "<|im_start|>system\n"
        "You are a precise banking intent classifier. Select the single best matching "
        "intent ID from [00] to [76].<|im_end|>\n"
        "<|im_start|>user\n"
        f"Intent Categories:\n{catalog}\n\n"
        "Customer Query: "
    )


def build_query_suffix_text(query_text: str) -> str:
    """Per-sample suffix suppressing Qwen3 <think> block and priming Jev bracketed output."""
    return (
        f"{query_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
        "Best answer: ["
    )


def build_generative_prompt_text(
    query_text: str,
    labels: Sequence[str],
) -> str:
    """Generative decision prompt ending right after `<think>\\n\\n</think>\\n\\n`."""
    catalog = "\n".join(f"[{i:02d}] {lbl}" for i, lbl in enumerate(labels))
    return (
        "<|im_start|>system\n"
        "You are a banking customer intent classifier. Output ONLY the matching two-digit ID "
        "in brackets such as [12] and nothing else.<|im_end|>\n"
        "<|im_start|>user\n"
        f"Intent Categories:\n{catalog}\n\n"
        f"Customer Query: {query_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def build_boolq_prompt_text(sample: BoolQSample) -> str:
    """Structured Jev binary decision prompt for BoolQ."""
    return (
        "<|im_start|>system\n"
        "You are a precise reading comprehension verifier. Decide whether the passage "
        "supports answering Yes [1] or No [0].<|im_end|>\n"
        "<|im_start|>user\n"
        "Candidates:\n"
        "[0] False (No)\n"
        "[1] True (Yes)\n\n"
        f"Passage: {sample.passage}\n"
        f"Question: {sample.question}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
        "Best answer: ["
    )
