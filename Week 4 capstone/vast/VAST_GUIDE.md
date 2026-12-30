# Running the pipeline on Vast.ai

This is the workflow used for this project. The GPU was rented on the Vast website, and I worked on it from VS Code on Windows with the Remote - SSH extension. The project files sit directly in `/workspace` on the instance.

Parts 1 and 2 are done once. Parts 3 to 9 are repeated for every rental.

## What the run used

| Item | Value |
|---|---|
| Template | PyTorch (Vast), disk set to 80 GB |
| GPU | NVIDIA GeForce RTX 4090 (48 GB variant) |
| Python environment | `/venv/main`, activated automatically on login |
| Model download (first run) | about 25 seconds for the 16 GB of weights |
| Smoke test (5 steps) | about 19 seconds of training |
| Full training (30 steps, 3 epochs) | 88.8 seconds |
| Merged model size | 16.1 GB |

## 1. Create an SSH key (once, on Windows)

Use PowerShell, not WSL, because VS Code uses the Windows SSH client.

```powershell
ssh-keygen -t ed25519 -f $HOME\.ssh\id_ed25519_vast
```

Type a passphrase twice. Nothing shows on screen while you type. Save the passphrase in a password manager: a forgotten passphrase cannot be recovered, and the key then has to be replaced.

Make Windows remember the passphrase, so VS Code does not ask for it on every connection:

```powershell
# PowerShell as Administrator, once:
Get-Service ssh-agent | Set-Service -StartupType Automatic
Start-Service ssh-agent

# Normal PowerShell:
ssh-add $HOME\.ssh\id_ed25519_vast
```

Check that the Windows SSH client is the one in use. The first line should be `C:\Windows\System32\OpenSSH\ssh.exe`:

```powershell
where.exe ssh
```

## 2. Add the key to Vast and install the VS Code extension (once)

Copy the public key to the clipboard:

```powershell
Get-Content $HOME\.ssh\id_ed25519_vast.pub | Set-Clipboard
```

Paste it with Ctrl+V at https://cloud.vast.ai/manage-keys/ and save. A valid key is one line starting with `ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI`. Never retype it by hand: one wrong character and Vast rejects it. To check the key file locally:

```powershell
ssh-keygen -l -f $HOME\.ssh\id_ed25519_vast.pub
```

It should print a line ending in `(ED25519)`.

Keys only apply to instances created after you add them, so add the key **before** renting.

In VS Code, open Extensions and install **Remote - SSH** by Microsoft.

## 3. Rent a GPU

1. On cloud.vast.ai, open **Templates**, choose **PyTorch (Vast)**, and set the disk to **80 GB**. The base model is about 16 GB, the merged model another 16 GB, plus checkpoints and the pip cache.
2. Choose a GPU with bf16 support and at least 24 GB of memory: RTX 4090, RTX 3090 or A5000/A6000. Avoid RTX 50-series and other Blackwell cards, which fail with this pinned stack, and V100 or T4 cards, which have no bf16.
3. Prefer verified hosts. Some hosts are in regions where Hugging Face downloads can be slow or blocked; `setup_instance.sh` checks this.
4. Rent it, open **Instances**, and wait for **Running**.
5. Click the SSH icon on the instance. The dialog shows a command such as:

   ```
   ssh -p 56987 root@69.176.92.125 -L 8080:localhost:8080
   ```

   The number after `-p` is the port, and the address after `root@` is the IP. Choose Direct if you are offered it. The `-L 8080:localhost:8080` part is optional port forwarding, which this project does not use.

## 4. Test the connection in PowerShell

Use **your** IP and port. The values in this guide are examples, and using them gives `Connection refused`.

```powershell
ssh -i $HOME\.ssh\id_ed25519_vast -p YOUR_PORT root@YOUR_IP
```

- The first time, type the full word `yes` when asked whether to continue connecting.
- Success looks like:
  - the message "Welcome to your vast.ai container! This session is running in tmux";
  - `Activated conda/uv virtual environment at /venv/main`;
  - a prompt like `(main) root@C.68836310:/workspace$`;
  - a green tmux bar at the bottom.
- A line telling AI agents to read `/etc/vast-agents-guide.md` is Vast's login banner. Ignore it.
- If junk such as `61;4;6;7;...52c0;10;1c` appears on the command line, press Ctrl+C before typing. It is harmless terminal noise from tmux.
- Check the GPU with `nvidia-smi` and the disk with `df -h /workspace`, which should show about 80G.
- Leave with `exit`, repeated until PowerShell's prompt returns.

## 5. Connect VS Code

1. Press F1, run **Remote-SSH: Open SSH Configuration File**, and choose `C:\Users\<you>\.ssh\config`.
2. Add this block with your IP and port, then save. These two lines change with every rental.

   ```
   Host vast
       HostName 69.176.92.125
       Port 56987
       User root
       IdentityFile ~/.ssh/id_ed25519_vast
       IdentitiesOnly yes
   ```

   `IdentitiesOnly yes` stops VS Code trying any other key you have, which avoids passphrase prompts for the wrong key.

3. Press F1, run **Remote-SSH: Connect to Host**, and choose **vast**. If asked, pick **Linux** and **Continue**.
4. You are connected when the bottom-left corner shows **SSH: vast**.

## 6. Upload the project and add your keys

1. In the connected window, choose **File > Open Folder**, enter `/workspace/` and click OK.
2. Drag the **contents** of the project folder from Windows File Explorer into the VS Code file panel, so that `config.py`, `fine_tune.py`, `data/` and the rest sit directly in `/workspace`. The scripts find their files relative to their own location, so no other folder name is needed.
3. Open a terminal with **Terminal > New Terminal**. It opens inside tmux, in `/workspace`.
4. Create the secrets file:

   ```bash
   cp .env.example .env
   ```

   Open `.env` in VS Code and set:
   - `HF_TOKEN`: an account approved for Llama 3.1;
   - `OPENAI_API_KEY`;
   - `JUDGE_MODEL`, if not the default `gpt-4o-mini`;
   - `VAST_HOURLY_RATE`: the instance's price per hour.

   Save with Ctrl+S. `.env` is gitignored, so it never reaches GitHub.

## 7. Run the pipeline

All commands run from `/workspace`.

```bash
bash vast/setup_instance.sh           # installs packages; checks GPU, disk, versions and Llama access
bash vast/run_pipeline.sh --smoke     # 5 training steps; the first run also downloads the model
bash vast/run_pipeline.sh             # full run
```

**What `setup_instance.sh` should show:**
- the GPU name;
- about 80G of disk;
- `numpy 1.26.x`;
- `CUDA available: True`;
- `Access OK for meta-llama/Meta-Llama-3.1-8B-Instruct`.

**What a good smoke test shows:** loss and `eval_loss` lines, `Done ... Adapter saved`, and no `Could not find response key` warning. A `use_reentrant` warning from PyTorch is harmless.

**What the full run does, in order:** data check, training, loss report, merge, 5 inference samples, verification gate, evaluation. Each step writes a log to `outputs/`, for example `outputs/fine_tune.log`.

**If the verification gate fails,** the pipeline stops before evaluation on purpose. In this project the gate passed 4 of 5 checks. Read `outputs/verification_report.md`, record what failed, then run the evaluation on its own:

```bash
python evaluate_models.py 2>&1 | tee outputs/evaluate.log
```

To rescore saved answers without generating them again, which needs no GPU, add `--skip-generation`.

**If VS Code disconnects or the laptop sleeps,** the job keeps running inside tmux. Reconnect (part 5), open a terminal, then:

```bash
tmux ls                      # lists sessions
tmux attach -t SESSION_NAME
```

**To check whether a script is still running:**

```bash
ps aux | grep -E "python .*\.py" | grep -v grep
```

**To see how far the pipeline got,** run `ls outputs reports`: each finished step leaves a log. `comparison_results.csv` appears in `/workspace` only after the evaluation completes.

## 8. Publish to GitHub from the instance

1. Keep Vast's own files out of the repository, and set your Git identity:

   ```bash
   printf "AGENTS.md\nCLAUDE.md\n" >> .gitignore
   git config --global user.name "Peter Kimani"
   git config --global user.email "your-github-email@example.com"
   ```

2. Open the **Source Control** panel in VS Code and click **Publish to GitHub**. Sign in through the browser when asked.
3. Name the repository `kenya-election-integrity-assistant`. Choose private until the memo and reports are final, then make it public or add the instructor as a collaborator.
4. In the file list, check that none of these is included:
   - `.env`
   - `AGENTS.md` and `CLAUDE.md`
   - `election-integrity-llama-adapter/` and `election-integrity-llama-merged/`
   - `__pycache__/`
5. Open the repository on GitHub and confirm that `README.md`, `data/test.jsonl`, `comparison_results.csv`, `memo.md`, `reports/` and the scripts are there.

For later edits, go to **Source Control**, type a message, then click **Commit** and **Sync Changes**.

## 9. Download what GitHub does not hold, then destroy the instance

The model folders are too large for GitHub. If you want to keep the trained adapter, right-click `election-integrity-llama-adapter/` in the VS Code file panel and choose **Download** (about 170 MB). The merged model (16 GB) can be rebuilt from the adapter with `merge_model.py`.

Note the total cost from the Vast billing page for the memo.

Then close the remote connection and **destroy** the instance on the Vast website (trash icon). Stopping only pauses GPU billing, and storage is still charged. Destroying deletes everything, so check GitHub first.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `Connection refused` | Wrong IP or port (for example, example values from a guide), or the instance is not running | Copy the IP and port again from the instance's SSH dialog |
| `Permission denied (publickey)` or a password prompt | The key was not on Vast when you rented, or it was pasted wrongly | Re-add the key by pasting from the clipboard, then rent a new instance |
| `Enter passphrase for key` and the passphrase is forgotten | The passphrase cannot be recovered | Create a new key (part 1), add it (part 2), and rent a new instance |
| `Enter passphrase for key` on every connection | ssh-agent is not holding the key | Run `ssh-add $HOME\.ssh\id_ed25519_vast` again |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | An IP and port reused from an earlier rental | `ssh-keygen -R "[YOUR_IP]:YOUR_PORT"`, then connect again |
| Junk like `61;4;6;7;...c` on the command line | tmux terminal queries printed as text | Press Ctrl+C; harmless |
| Disk shows 16G instead of 80G | The disk setting did not apply | Destroy the instance and rent again with 80 GB |
| Llama access check fails in setup | Token missing or wrong, licence not approved, or a blocked host | Check `HF_TOKEN` in `.env` and the licence on Hugging Face, or rent a host elsewhere |
| NumPy 2 error | A package upgraded NumPy | `pip install "numpy<2"`, then run the setup script again |
| `Could not find response key` in the training log | Loss masking is not finding the assistant turns | Stop and check `fine_tune.py` before the full run |
| `tail: cannot open 'outputs/...'` | The terminal is in the wrong folder, or that step has not run | `cd /workspace`, then `ls outputs` |
| Pipeline stops with `REVIEW REQUIRED` | The verification gate failed a check | Read `outputs/verification_report.md`, then run `evaluate_models.py` on its own |