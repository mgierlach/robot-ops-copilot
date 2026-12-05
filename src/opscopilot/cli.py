"""Human-side CLI: the only way a ticket leaves `pending`.

usage: python -m opscopilot.cli tickets [--status pending]
       python -m opscopilot.cli approve <id> | reject <id>
"""
import argparse
import json

from .tools import Store, list_tickets


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tickets"); t.add_argument("--status")
    for c in ("approve", "reject"):
        sub.add_parser(c).add_argument("ticket_id", type=int)
    a = ap.parse_args()
    s = Store()
    if a.cmd == "tickets":
        print(json.dumps(list_tickets(s, a.status), indent=1))
        return
    new = "approved" if a.cmd == "approve" else "rejected"
    s.x("UPDATE tickets SET status = ? WHERE ticket_id = ? AND status = 'pending'", (new, a.ticket_id))
    print(json.dumps(list_tickets(s), indent=1))


if __name__ == "__main__":
    main()
