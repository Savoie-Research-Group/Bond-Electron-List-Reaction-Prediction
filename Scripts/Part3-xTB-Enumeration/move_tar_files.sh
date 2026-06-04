#!/bin/bash
#$ -N ZhaoC_tar_files     
#$ -cwd                  
#$ -j y                  
#$ -S /bin/bash          
#$ -pe smp 4

# Define your source and destination directories
SRC_DIR="/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/Zhao_CRC_SSM-IRC-bundled/merged_results/"
DEST_DIR="/groups/bsavoie2/GoldDIGR-Enumeration/Round-1-Negatives/combined/"

# Ensure the destination directory exists
mkdir -p "$DEST_DIR"

echo "Moving files from $SRC_DIR to $DEST_DIR..."

# The updated find command using SRC_DIR instead of .
find "$SRC_DIR" -maxdepth 1 -name "*.tar.gz" -print0 | xargs -0 -n 500 -P 4 mv -t "$DEST_DIR"

echo "Move complete!"

