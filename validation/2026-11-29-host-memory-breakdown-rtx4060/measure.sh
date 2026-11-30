R=$HOME/rcs-gpu; B=$R/llama.cpp/build-cuda/bin; O=$R/runs/10-rss-breakdown; mkdir -p $O
for m in qwen2.5-0.5b-instruct-q4_k_m qwen2.5-3b-instruct-q4_k_m; do
 for ngl in 999 0; do
  $B/llama-bench -m $R/models/$m.gguf -p 128 -n 32 -t 4 -r 3 -ngl $ngl $( [ $ngl = 0 ] && echo "-dev none" ) -o json > $O/$m-ngl$ngl.json 2>/dev/null & P=$!
  mx_rss=0; mx_anon=0; mx_file=0
  while kill -0 $P 2>/dev/null; do
    s=$(awk '/^VmRSS|^RssAnon|^RssFile/{print $2}' /proc/$P/status 2>/dev/null | tr '\n' ' ')
    set -- $s; [ -n "$1" ] && { [ $1 -gt $mx_rss ] && mx_rss=$1; [ $2 -gt $mx_anon ] && mx_anon=$2; [ $3 -gt $mx_file ] && mx_file=$3; }
    sleep 0.05
  done
  echo "$m ngl=$ngl peak_kB VmRSS=$mx_rss RssAnon=$mx_anon RssFile=$mx_file" | tee -a $O/summary.txt
 done
done
