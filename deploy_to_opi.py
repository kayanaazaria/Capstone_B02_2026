#!/usr/bin/env python3
"""
deploy_to_opi.py — Script untuk deploy kode ke Orange Pi
Bisa menggunakan Paramiko atau perintah native SCP.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_HOST = "192.168.100.198"
DEFAULT_USER = "b02"
DEFAULT_PASS = "capstone"
REMOTE_DIR = "~/fall_detector_project"

FILES_TO_SYNC = [
    "run_live_esp.py",
    "run_replay_file.py",
    "realtime_record_20261009_155342.csv",
]


def deploy_via_scp(host: str, user: str):
    print(f"[*] Menggunakan SCP untuk upload ke {user}@{host}:{REMOTE_DIR}...")
    # Buat direktori remote
    subprocess.run(["ssh", f"{user}@{host}", f"mkdir -p {REMOTE_DIR}"], check=False)

    # Kirim file individual
    for f in FILES_TO_SYNC:
        if os.path.exists(f):
            print(f"[*] Mengirim {f}...")
            subprocess.run(["scp", f, f"{user}@{host}:{REMOTE_DIR}/{f}"], check=False)

    # Kirim folder live_continuous
    if os.path.exists("live_continuous"):
        print("[*] Mengirim folder live_continuous/...")
        subprocess.run(["scp", "-r", "live_continuous", f"{user}@{host}:{REMOTE_DIR}/"], check=False)

    print("[+] Selesai via SCP!")


def deploy_via_paramiko(host: str, user: str, password: str):
    import paramiko
    print(f"[*] Menghubungi {user}@{host} via Paramiko...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, username=user, password=password, timeout=10)

    stdin, stdout, stderr = ssh.exec_command(f"mkdir -p {REMOTE_DIR}")
    stdout.channel.recv_exit_status()

    sftp = ssh.open_sftp()

    def put_dir(localpath, remotepath):
        try:
            sftp.mkdir(remotepath)
        except IOError:
            pass
        for item in os.listdir(localpath):
            l_item = os.path.join(localpath, item)
            r_item = f"{remotepath}/{item}"
            if os.path.isdir(l_item):
                put_dir(l_item, r_item)
            else:
                sftp.put(l_item, r_item)

    for f in FILES_TO_SYNC:
        if os.path.exists(f):
            print(f"[*] Uploading {f}...")
            sftp.put(f, f"/home/{user}/fall_detector_project/{f}")

    if os.path.exists("live_continuous"):
        print("[*] Uploading live_continuous/...")
        put_dir("live_continuous", f"/home/{user}/fall_detector_project/live_continuous")

    sftp.close()
    ssh.close()
    print("[+] Selesai via Paramiko!")


def main():
    parser = argparse.ArgumentParser(description="Deploy detector files to Orange Pi")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"IP Orange Pi (default: {DEFAULT_HOST})")
    parser.add_argument("--user", default=DEFAULT_USER, help=f"User (default: {DEFAULT_USER})")
    parser.add_argument("--password", default=DEFAULT_PASS, help="Password SSH")
    args = parser.parse_args()

    try:
        import paramiko
        deploy_via_paramiko(args.host, args.user, args.password)
    except ImportError:
        deploy_via_scp(args.host, args.user)


if __name__ == "__main__":
    main()
