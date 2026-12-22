for rc in 3 4 5 6; do
  echo "== RC=$rc"
  RC=$rc LS="1 2 3 4 6 8 12 16 24 32 48 64 96 128 192 256 384 512 768 1024" python3 scalar_model_reg.py 2>&1 | tail -20
done
