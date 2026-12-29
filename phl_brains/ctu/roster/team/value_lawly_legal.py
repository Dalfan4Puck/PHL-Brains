from __future__ import annotations


def legal(command):
    if command[3] < 0.5 and command[8:10].any():
        copy = command.copy()
        copy[8:10] = 0.0
        return copy
    return command
