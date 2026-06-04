SRC="/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/a2"
DEST="/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/21"

cd "$SRC"
find . -maxdepth 1 -name "*.tar.gz" -print0 \
  | shuf -z -n 500 \
  | xargs -0 -I {} mv -- {} "$DEST/"

