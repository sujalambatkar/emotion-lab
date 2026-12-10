#!/bin/bash
# Double-click to open Emotion Lab. Close this window to stop it.
cd "$(dirname "$0")" || exit 1
( sleep 1; open "http://localhost:8765" ) &
exec python3 -m http.server 8765 --bind 127.0.0.1
