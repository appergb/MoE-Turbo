"""Single read-only subagent request to the local service."""

from qwen_local.subagent import ask_local

if __name__ == "__main__":
    reply = ask_local("Implement signed integer ceiling division ceil_div(a, b) in Python. Return code only.")
    print(reply["text"])
