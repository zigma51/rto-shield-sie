#!/usr/bin/env bash
# OWNER: A
# Usage: scripts/simulate.sh order samples/order_priya.json
#        scripts/simulate.sh courier RS-1001 NDR CUSTOMER_UNAVAILABLE
set -euo pipefail
BASE_URL="${BASE_URL:-http://localhost:8000}"
SECRET="${WEBHOOK_SECRET:-dev-secret}"
sig() { printf '%s' "$1" | openssl dgst -sha256 -hmac "$SECRET" -hex | sed 's/^.* //'; }
post() { local path="$1" body="$2"; curl -sS -X POST "$BASE_URL$path" -H "Content-Type: application/json" -H "X-RTO-Signature: $(sig "$body")" --data-binary "$body"; echo; }
case "${1:-}" in
  order) body="$(python3 -c 'import json,sys,time; d=json.load(open(sys.argv[1])); d["event_id"]=f"evt_{int(time.time())}"; print(json.dumps(d,separators=(",",":")))' "$2")"; post /webhooks/orders "$body" ;;
  courier) body="$(python3 -c 'import datetime,json,sys,time; o,s,r=sys.argv[1],sys.argv[2],sys.argv[3]; print(json.dumps({"event_id":f"evt_{int(time.time())}","order_id":o,"awb":"AWB0000000000","status":s,"ndr_reason":r or None,"ts":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},separators=(",",":")))' "$2" "$3" "${4:-}")"; post /webhooks/courier "$body" ;;
  *) echo "usage: $0 order <file> | courier <order_id> <status> [ndr_reason]"; exit 1 ;;
esac
