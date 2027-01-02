"""FlightSense CLI runner and DGCA / international passenger-compensation engine."""

from __future__ import annotations

from pathlib import Path
import argparse
import datetime as dt
import hashlib
import hmac
import secrets
import sqlite3
import subprocess
import sys

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "flightsense.db"
STARTING_WALLET_INR = 100000.0


def _connect_db() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create SQLite tables for users, travel wallet, bookings, and verified reviews."""
    with _connect_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                wallet_balance REAL NOT NULL DEFAULT 100000.0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pnr TEXT UNIQUE NOT NULL,
                user_id INTEGER NOT NULL,
                airline TEXT NOT NULL,
                origin TEXT NOT NULL,
                destination TEXT NOT NULL,
                route TEXT NOT NULL,
                departure_dt TEXT NOT NULL,
                scheduled_arrival_dt TEXT NOT NULL,
                predicted_delay_min INTEGER NOT NULL,
                predicted_arrival_dt TEXT NOT NULL,
                actual_delay_min INTEGER,
                weather_summary TEXT,
                travel_class TEXT NOT NULL,
                passengers INTEGER NOT NULL,
                fare_paid REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'Booked',
                care_provided TEXT DEFAULT 'None Required',
                experience_shared INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS verified_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                booking_id INTEGER UNIQUE NOT NULL,
                user_id INTEGER NOT NULL,
                pnr TEXT NOT NULL,
                name TEXT NOT NULL,
                airline TEXT NOT NULL,
                route TEXT NOT NULL,
                rating INTEGER NOT NULL,
                delay_minutes INTEGER NOT NULL,
                compensation_received TEXT NOT NULL,
                comment TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (booking_id) REFERENCES bookings(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
            """
        )


def _hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${digest}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt, expected = stored.split("$", 1)
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return hmac.compare_digest(actual, expected)


def register_user(username: str, full_name: str, email: str, password: str) -> tuple[bool, str]:
    """Register a new traveller and credit ₹1,00,000 starting travel wallet."""
    init_db()
    username = username.strip().lower()
    full_name = full_name.strip()
    email = email.strip().lower()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not full_name:
        return False, "Full name is required."
    if "@" not in email or "." not in email:
        return False, "Please enter a valid email address."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."

    try:
        with _connect_db() as conn:
            conn.execute(
                """
                INSERT INTO users (username, full_name, email, password_hash, wallet_balance, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (username, full_name, email, _hash_password(password), STARTING_WALLET_INR, dt.datetime.now().isoformat(timespec="seconds")),
            )
        return True, f"Account created! ₹{STARTING_WALLET_INR:,.0f} has been added to your travel wallet."
    except sqlite3.IntegrityError:
        return False, "That username or email is already registered."


def authenticate_user(identifier: str, password: str) -> dict | None:
    """Authenticate by username or email."""
    init_db()
    ident = identifier.strip().lower()
    with _connect_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (ident, ident),
        ).fetchone()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "email": row["email"],
        "wallet_balance": float(row["wallet_balance"]),
        "created_at": row["created_at"],
    }


def get_user(user_id: int) -> dict | None:
    init_db()
    with _connect_db() as conn:
        row = conn.execute("SELECT id, username, full_name, email, wallet_balance, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def reset_wallet(user_id: int, amount: float = STARTING_WALLET_INR) -> None:
    init_db()
    with _connect_db() as conn:
        conn.execute("UPDATE users SET wallet_balance = ? WHERE id = ?", (float(amount), user_id))


def create_booking(
    user_id: int,
    airline: str,
    origin: str,
    destination: str,
    departure_dt: str,
    scheduled_arrival_dt: str,
    predicted_delay_min: int,
    predicted_arrival_dt: str,
    weather_summary: str,
    travel_class: str,
    passengers: int,
    fare_total: float,
) -> tuple[bool, str, str | None]:
    """Atomically deduct fare from user's ₹ wallet and record a flight booking."""
    init_db()
    fare_total = round(float(fare_total), 2)
    with _connect_db() as conn:
        row = conn.execute("SELECT wallet_balance FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return False, "User account not found.", None
        balance = float(row["wallet_balance"])
        if balance < fare_total:
            return False, f"Insufficient wallet balance (₹{balance:,.0f} available, ₹{fare_total:,.0f} required).", None

        pnr = "FS-" + secrets.token_hex(3).upper()
        conn.execute("UPDATE users SET wallet_balance = ? WHERE id = ?", (balance - fare_total, user_id))
        conn.execute(
            """
            INSERT INTO bookings (
                pnr, user_id, airline, origin, destination, route,
                departure_dt, scheduled_arrival_dt, predicted_delay_min, predicted_arrival_dt,
                weather_summary, travel_class, passengers, fare_paid, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Booked', ?)
            """,
            (
                pnr, user_id, airline, origin, destination, f"{origin}-{destination}",
                departure_dt, scheduled_arrival_dt, int(predicted_delay_min), predicted_arrival_dt,
                weather_summary, travel_class, int(passengers), fare_total,
                dt.datetime.now().isoformat(timespec="seconds"),
            ),
        )
    return True, f"Booked! PNR {pnr} — ₹{fare_total:,.0f} deducted. Remaining balance: ₹{balance - fare_total:,.0f}.", pnr


def refresh_completed_bookings(user_id: int) -> None:
    """Automatically mark booked flights as Completed once their predicted arrival time passes."""
    init_db()
    now = dt.datetime.now()
    with _connect_db() as conn:
        rows = conn.execute(
            "SELECT id, predicted_arrival_dt, predicted_delay_min FROM bookings WHERE user_id = ? AND status = 'Booked'",
            (user_id,),
        ).fetchall()
        for r in rows:
            try:
                pred_arr = dt.datetime.fromisoformat(r["predicted_arrival_dt"])
                if now >= pred_arr:
                    delay_min = int(r["predicted_delay_min"])
                    care = _care_label_for_delay(delay_min)
                    conn.execute(
                        "UPDATE bookings SET status = 'Completed', actual_delay_min = ?, care_provided = ? WHERE id = ?",
                        (delay_min, care, r["id"]),
                    )
            except ValueError:
                continue


def _care_label_for_delay(delay_min: int, cancelled: bool = False) -> str:
    if cancelled:
        return "Full Refund"
    if delay_min > 1440 or delay_min > 360:
        return "Hotel Room + Transfer + Meals" if delay_min > 420 else "Meals + Alternate Flight / Full Refund"
    if delay_min >= 120:
        return "Complimentary Meals / Refreshments"
    if delay_min >= 45:
        return "Updates & Priority Assistance"
    return "None Required"


def simulate_booking(booking_id: int, user_id: int, outcome: str) -> tuple[bool, str]:
    """Simulate a flight outcome so users can test post-journey completion, care, refunds & reviews."""
    init_db()
    with _connect_db() as conn:
        row = conn.execute("SELECT * FROM bookings WHERE id = ? AND user_id = ?", (booking_id, user_id)).fetchone()
        if not row:
            return False, "Booking not found."
        if row["status"] != "Booked":
            return False, f"Booking is already {row['status']}."

        if outcome == "On Time (0 min delay)":
            actual_delay = 0
            status = "Completed"
            care = "None Required"
            msg = f"Simulation complete: {row['pnr']} arrived on time! You can now share your experience."
        elif outcome == "Predicted Delay":
            actual_delay = int(row["predicted_delay_min"])
            status = "Completed"
            care = _care_label_for_delay(actual_delay)
            msg = f"Simulation complete: {row['pnr']} arrived with predicted delay ({actual_delay} min). Care: {care}."
        elif outcome == "Severe Delay (+4 hr)":
            actual_delay = 240
            status = "Completed"
            care = "Complimentary Meals / Refreshments"
            msg = f"Simulation complete: {row['pnr']} delayed 4 hours. Care unlocked: {care}."
        elif outcome == "Overnight Delay (+7.5 hr)":
            actual_delay = 450
            status = "Completed"
            care = "Hotel Room + Transfer + Meals"
            msg = f"Simulation complete: {row['pnr']} delayed 7.5 hours. Care unlocked: {care}."
        elif outcome == "Cancelled (100% Refund)":
            actual_delay = 0
            status = "Cancelled (Refunded)"
            care = "Full Refund"
            conn.execute("UPDATE users SET wallet_balance = wallet_balance + ? WHERE id = ?", (float(row["fare_paid"]), user_id))
            msg = f"Simulation complete: {row['pnr']} cancelled. ₹{row['fare_paid']:,.0f} refunded back to your wallet!"
        else:
            return False, "Unknown simulation outcome."

        conn.execute(
            "UPDATE bookings SET status = ?, actual_delay_min = ?, care_provided = ? WHERE id = ?",
            (status, actual_delay, care, booking_id),
        )
    return True, msg


def list_user_bookings(user_id: int) -> list[dict]:
    init_db()
    refresh_completed_bookings(user_id)
    with _connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM bookings WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def record_verified_review(
    booking_id: int,
    user_id: int,
    rating: int,
    compensation_received: str,
    comment: str,
) -> tuple[bool, str, dict | None]:
    """Save a verified post-journey review linked to a completed booking."""
    init_db()
    comment = comment.strip()
    if not comment:
        return False, "Please write a short review comment.", None
    with _connect_db() as conn:
        bk = conn.execute("SELECT * FROM bookings WHERE id = ? AND user_id = ?", (booking_id, user_id)).fetchone()
        if not bk:
            return False, "Booking not found.", None
        if bk["status"] == "Booked":
            return False, "Complete or simulate this journey before sharing your experience.", None
        if bk["experience_shared"]:
            return False, "You have already shared an experience for this booking.", None
        user = conn.execute("SELECT full_name FROM users WHERE id = ?", (user_id,)).fetchone()
        name = user["full_name"] if user else "Verified Traveller"
        now_date = dt.date.today().isoformat()
        delay_min = int(bk["actual_delay_min"] if bk["actual_delay_min"] is not None else bk["predicted_delay_min"])

        conn.execute(
            """
            INSERT INTO verified_reviews (
                booking_id, user_id, pnr, name, airline, route, rating,
                delay_minutes, compensation_received, comment, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (booking_id, user_id, bk["pnr"], name, bk["airline"], bk["route"], int(rating), delay_min, compensation_received, comment, now_date),
        )
        conn.execute("UPDATE bookings SET experience_shared = 1 WHERE id = ?", (booking_id,))

    csv_entry = {
        "date": now_date,
        "name": f"{name} ✓",
        "airline": bk["airline"],
        "route": bk["route"],
        "rating": int(rating),
        "delay_minutes": delay_min,
        "compensation_received": compensation_received,
        "comment": f"[PNR {bk['pnr']}] {comment}",
    }
    return True, f"Thank you! Your verified review for {bk['pnr']} is published.", csv_entry


def run_command(command: list[str]) -> None:
    print("\n$ " + " ".join(command))
    result = subprocess.run(command, cwd=str(BASE_DIR))
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def policy_assistant(
    delay_hours: float = 0,
    block_time: str = "short",
    departure_hour: int = 12,
    domestic: bool = True,
    situation: str = "delay",
    fare_inr: float = 6000,
    notice_hours: float = 2,
    extraordinary: bool = False,
    distance_km: int = 1200,
) -> dict:
    """Estimate passenger care & compensation guidance (India DGCA + EU261 ref for intl).

    This is educational guidance only, not legal advice or a guaranteed payout.
    """
    block_hours = {"short": 2.5, "medium": 5.0, "long": 24.0}.get(block_time, 2.5)
    meal_threshold = 2 if block_hours <= 2.5 else (3 if block_hours <= 5 else 4)
    hour = int(departure_hour) % 24
    night_departure = hour >= 20 or hour < 3

    entitlements: list[dict] = []
    estimated_cash = "Not generally applicable for ordinary domestic delays."
    hotel_eligible = False
    meal_eligible = False
    refund_eligible = False

    if situation == "delay":
        if extraordinary:
            entitlements.append({
                "category": "Extraordinary Circumstances",
                "status": "Caution",
                "detail": "Severe weather, ATC restrictions, security threats or political unrest may exempt airlines from cash compensation, though basic care (water/meals/updates) is still commonly provided where feasible.",
            })
        if delay_hours >= meal_threshold:
            meal_eligible = True
            entitlements.append({
                "category": "Food & Refreshments",
                "status": "Likely Eligible",
                "detail": f"Delay ({delay_hours:.1f} hr) meets the {meal_threshold}-hour threshold for a {block_time} block-time flight. Request free meals/refreshments if you checked in on time.",
            })
        else:
            entitlements.append({
                "category": "Food & Refreshments",
                "status": "Not Yet Reached",
                "detail": f"Meal threshold for this block time is {meal_threshold} hours (current: {delay_hours:.1f} hr). Keep monitoring airline updates.",
            })

        if delay_hours >= 2:
            entitlements.append({
                "category": "Communication Access",
                "status": "Recommended Request",
                "detail": "Ask the airline desk for free phone call, email or Wi-Fi support to notify family, hotels or onward transport.",
            })

        if domestic and delay_hours > 6:
            refund_eligible = True
            entitlements.append({
                "category": "Alternate Flight or Full Refund",
                "status": "Likely Eligible",
                "detail": "For domestic delays over 6 hours, airlines are generally expected to offer an alternate flight within 6 hours or a 100% refund of the ticket (subject to DGCA notice & circumstances).",
            })

        if delay_hours > 24 or (night_departure and delay_hours > 6):
            hotel_eligible = True
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Likely Eligible",
                "detail": "Delay exceeds 24 hours (or >6 hours for a scheduled night departure between 8 PM and 3 AM). Free hotel accommodation and round-trip airport transfers may apply under DGCA rules.",
            })
        else:
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Not Yet Reached",
                "detail": "Hotel accommodation is generally linked to delays over 24 hours, or over 6 hours for night departures (8 PM–3 AM).",
            })

        if not domestic and not extraordinary and delay_hours >= 3:
            eu_amount = "€250" if distance_km <= 1500 else ("€400" if distance_km <= 3500 else "€600")
            estimated_cash = f"If departing from the EU/UK (or flying an EU/UK carrier into the EU/UK), EU261/UK261 may provide {eu_amount} for arrival delays ≥ 3 hours. Otherwise, check the operating country's rules."

    elif situation == "cancelled":
        meal_eligible = True
        refund_eligible = True
        entitlements.append({
            "category": "Alternate Flight or Full Refund",
            "status": "Likely Eligible",
            "detail": "You can choose between a comparable alternate flight at no extra cost or a full refund of the unused ticket.",
        })
        entitlements.append({
            "category": "Food & Refreshments",
            "status": "Likely Eligible",
            "detail": "Complimentary meals/refreshments should be offered while waiting for an alternate flight at the airport.",
        })
        if delay_hours > 6 or night_departure:
            hotel_eligible = True
            entitlements.append({
                "category": "Hotel Room & Airport Transfer",
                "status": "Check Eligibility",
                "detail": "If the alternate flight departs the next day or requires an overnight stay, ask for hotel accommodation and transfers.",
            })
        if extraordinary:
            estimated_cash = "Cancelled due to extraordinary circumstances (weather/ATC/security) generally exempts the airline from fixed cash compensation, though refund/rebooking still applies."
        elif domestic and notice_hours < 24:
            cap = 5000 if block_hours <= 1 else (7500 if block_hours <= 2 else 10000)
            est = min(cap, round(fare_inr * 0.85))
            estimated_cash = f"Under DGCA rules (if informed <24 hrs before departure and no suitable alternate offered), compensation may be up to ₹{cap:,} or booked one-way basic fare + fuel charge, whichever is less (rough estimate: ~₹{est:,})."
        elif domestic and notice_hours < 336:
            estimated_cash = "Informed 24 hours to 2 weeks prior: airline generally must offer an alternate flight within 2 hours of original time or a full refund."
        else:
            estimated_cash = "Informed ≥2 weeks prior: typically eligible for refund or rebooking, without additional cash compensation."

    elif situation == "denied_boarding":
        refund_eligible = True
        meal_eligible = True
        entitlements.append({
            "category": "Alternate Flight / Refund + Care",
            "status": "Likely Eligible",
            "detail": "If involuntarily denied boarding (overbooking) despite timely check-in, ask for rebooking or a full refund plus meals while waiting.",
        })
        if not extraordinary:
            est_1 = min(10000, round(fare_inr * 2))
            est_2 = min(20000, round(fare_inr * 4))
            estimated_cash = f"DGCA slab estimate (if no alternate flight within 1 hr): ~200% of one-way basic fare+fuel (capped ₹10,000 → ~₹{est_1:,}) if rebooked within 24 hr, or ~400% (capped ₹20,000 → ~₹{est_2:,}) if >24 hr."

    elif situation == "missed_connection":
        meal_eligible = True
        entitlements.append({
            "category": "Through-Ticket Protection",
            "status": "Check Booking Type",
            "detail": "If both flights are on a SINGLE PNR/ticket and the airline caused the miss, you are typically rebooked on the next available flight with meals/hotel if overnight. Separate self-transfer tickets are usually not covered.",
        })
        if delay_hours > 6 or night_departure:
            hotel_eligible = True
            entitlements.append({
                "category": "Overnight Hotel & Transfer",
                "status": "Check Eligibility",
                "detail": "For missed single-PNR connections requiring an overnight wait, ask the transfer desk for hotel accommodation and shuttle transport.",
            })
        estimated_cash = "Depends on PNR type (single vs separate), operating carrier, and domestic/international rules."

    elif situation == "baggage":
        entitlements.append({
            "category": "Property Irregularity Report (PIR)",
            "status": "Action Required Immediately",
            "detail": "Do NOT leave the arrivals hall before filing a PIR at the airline baggage desk. Keep the baggage tag sticker and boarding pass.",
        })
        entitlements.append({
            "category": "Interim Essentials Reimbursement",
            "status": "Keep All Receipts",
            "detail": "For delayed checked bags away from home, keep receipts for basic toiletries/clothing and ask the airline about interim allowance.",
        })
        estimated_cash = "DGCA domestic / Montreal Convention international caps apply for lost, delayed or damaged baggage; claims require PIR + item list + receipts."

    return {
        "situation": situation,
        "meal_eligible": meal_eligible,
        "hotel_eligible": hotel_eligible,
        "refund_eligible": refund_eligible,
        "entitlements": entitlements,
        "likely_assistance": [f"{e['category']}: {e['detail']}" for e in entitlements],
        "cash_compensation": estimated_cash,
        "documents": [
            "Ticket / PNR confirmation",
            "Boarding pass (physical or digital)",
            "Airline SMS / email delay or cancellation notices",
            "Delay certificate / written reason from gate desk",
            "Meal, hotel, taxi or essentials receipts",
            "Baggage tag & PIR (if baggage issue)",
        ],
        "escalation": [
            "Step 1: Speak to the airline airport duty manager / nodal officer.",
            "Step 2: Submit a written claim on the airline's grievance portal with all proof.",
            "Step 3: Escalate to the airline Appellate Authority if unresolved.",
            "Step 4: File a complaint on the official AirSewa portal (https://www.airsewa.gov.in/).",
        ],
        "complaint": "Use the airline nodal/appellate process and, if unresolved, the official AirSewa grievance portal.",
        "disclaimer": "General educational guidance only. Eligibility depends on the reason, delay duration, block time, check-in status, PNR structure, and current official regulations.",
    }


def main():
    parser = argparse.ArgumentParser(description="FlightSense project command-line runner")
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="Generate or clean dataset")
    setup.add_argument("--input", help="Optional real CSV path to clean")
    setup.add_argument("--rows", type=int, default=5000)

    train = sub.add_parser("train", help="Train all ML models & compare algorithms")
    train.add_argument("--input", default=str(BASE_DIR / "flightsense_dataset.csv"))

    sub.add_parser("dashboard", help="Start the Streamlit dashboard")

    rights = sub.add_parser("rights", help="Check passenger compensation & care rights")
    rights.add_argument("--situation", choices=["delay", "cancelled", "denied_boarding", "missed_connection", "baggage"], default="delay")
    rights.add_argument("--delay-hours", type=float, default=4.0)
    rights.add_argument("--block-time", choices=["short", "medium", "long"], default="medium")
    rights.add_argument("--departure-hour", type=int, default=21)
    rights.add_argument("--fare", type=float, default=6000)
    rights.add_argument("--international", action="store_true")
    rights.add_argument("--extraordinary", action="store_true")

    args = parser.parse_args()

    if args.command == "setup":
        cmd = [sys.executable, str(BASE_DIR / "dataset.py")]
        if args.input:
            cmd.extend(["--input", args.input])
        else:
            cmd.extend(["--rows", str(args.rows)])
        run_command(cmd)
    elif args.command == "train":
        run_command([sys.executable, str(BASE_DIR / "train.py"), "--input", args.input])
    elif args.command == "dashboard":
        run_command([sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app.py")])
    elif args.command == "rights":
        result = policy_assistant(
            delay_hours=args.delay_hours,
            block_time=args.block_time,
            departure_hour=args.departure_hour,
            domestic=not args.international,
            situation=args.situation,
            fare_inr=args.fare,
            extraordinary=args.extraordinary,
        )
        print(f"\n=== FlightSense Passenger Rights ({args.situation.upper()}) ===")
        for item in result["entitlements"]:
            print(f"• [{item['status']}] {item['category']}: {item['detail']}")
        print(f"\nCash compensation: {result['cash_compensation']}")
        print("Documents needed:", ", ".join(result["documents"]))
        print("\nEscalation:")
        for step in result["escalation"]:
            print(" ", step)
        print(f"\nNote: {result['disclaimer']}")


if __name__ == "__main__":
    main()
