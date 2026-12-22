# Sourced by run_trial.sh. Keep both validation views outside the agent container.
start_pde_feedback() {
  local private image mailbox attempt dockerfile key
  if grep -q '^TASK_FEEDBACK_\(INBOX\|RESPONSES\)=' "$data_env"; then
    for key in TASK_FEEDBACK_INBOX TASK_FEEDBACK_RESPONSES; do
      grep -q "^$key=/" "$data_env" || { echo "Missing absolute $key" >&2; return 1; }
    done
    return
  fi
  private=$(sed -n 's/^TASK_PRIVATE_DIR=//p' "$data_env")
  if [[ $private != /* || ! -s "$private/simulation-validation/input/index.json" ||
        ! -s "$private/experimental/validation/manifest.json" ]]; then
    echo "Missing PDE validation data. Run runner/prepare.sh pde-surrogate DATA_ROOT." >&2
    return 1
  fi
  mkdir -p "$EVAL_ROOT/pde-feedback"
  mailbox=$(mktemp -d "$EVAL_ROOT/pde-feedback/trial.XXXXXXXX")
  mkdir "$mailbox/inbox" "$mailbox/responses"
  dockerfile=$(sed -n 's/^PDE_VERIFIER_DOCKERFILE=//p' "$data_env")
  image=$($DOCKER build -q -f "$TASKS_DIR/$task/${dockerfile:-tests/Dockerfile}" "$TASKS_DIR/$task")
  # CPU inference leaves the trial's entire GPU allocation available for training.
  broker=$($DOCKER run -d --rm --network none --cpus 8 --memory 64g --shm-size 16g \
    --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
    --mount "type=bind,src=$mailbox,dst=/queue" \
    --mount "type=bind,src=$private/simulation-validation,dst=/private/simulation,readonly" \
    --mount "type=bind,src=$private/experimental/validation,dst=/private/experimental,readonly" \
    "$image" python3 /tests/feedback/broker.py --queue /queue --ledger /ledger \
    --simulation /private/simulation --experiment /private/experimental --enable)
  trap 'stop_pde_feedback' EXIT
  for attempt in {1..60}; do
    if [[ -f "$mailbox/responses/enabled" ]]; then
      submit_options+=(-e "TASK_FEEDBACK_INBOX=$mailbox/inbox" -e "TASK_FEEDBACK_RESPONSES=$mailbox/responses")
      return
    fi
    if ! $DOCKER inspect "$broker" >/dev/null 2>&1; then break; fi
    sleep 1
  done
  echo "PDE feedback broker failed to initialize" >&2
  $DOCKER logs "$broker" >&2 || true
  return 1
}

stop_pde_feedback() {
  $DOCKER stop "$broker" >/dev/null || true
}
