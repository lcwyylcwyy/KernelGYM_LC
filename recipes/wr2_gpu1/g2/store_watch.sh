# Sourced by run.sh. Only children of this launcher may be stopped.
store_failure() {
  local rc=$1
  local file="$R/ssd_writer_error.txt"
  if [[ ! -s "$file" ]]; then
    {
      printf '%s SSD writer PID %s exited status=%s\n' "$(date -Is)" "$ar" "$rc"
      tail -n 15 "$R/archive.log" || true
    } >"$file.tmp.$$"
    mv -f "$file.tmp.$$" "$file"
  fi
  cat "$file" >&2
  if [[ -n "${driver:-}" ]] && kill -0 "$driver" 2>/dev/null; then
    kill -TERM "$driver" 2>/dev/null || true
    for i in {1..50}; do
      kill -0 "$driver" 2>/dev/null || break
      sleep .2
    done
    kill -KILL "$driver" 2>/dev/null || true
    wait "$driver" 2>/dev/null || true
  fi
  exit 74
}
writer_alive() {
  local rc=0
  if ! kill -0 "$ar" 2>/dev/null; then
    wait "$ar" || rc=$?
    store_failure "$rc"
  fi
}
join_driver() {
  local first rc=0
  writer_alive
  wait -n -p first "$ar" "$driver" || rc=$?
  if [[ "${first:-}" == "$ar" ]]; then store_failure "$rc"; fi
  writer_alive
  if [[ "${first:-}" != "$driver" ]]; then
    wait "$driver" || return $?
    return 0
  fi
  return "$rc"
}
