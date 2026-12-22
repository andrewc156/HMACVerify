"""Run the installed benchmark command, forwarding all CLI options."""

import sys

from hmacverify.cli import app

if __name__ == "__main__":
    app(args=["benchmark", *sys.argv[1:]])
