"""Start Handwriting Studio.

    python run.py

Binds 0.0.0.0 so your phone or tablet can reach it over the same wifi -- that
is how you get real stylus input (Apple Pencil / S Pen) with pressure.
"""
import socket
import sys

import uvicorn


def lan_ip():
    """Best-effort local IP. No packets are actually sent to the probe address."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ip = lan_ip()
    print("\n  Handwriting Studio")
    print("  ------------------")
    print("  On this computer:   http://localhost:%d" % port)
    print("  On phone / tablet:  http://%s:%d   (same wifi)" % (ip, port))
    print("  Stop with Ctrl+C\n")
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
