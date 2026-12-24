#!/bin/bash
# Start the second SOTA worker on GPU 0, but only once that card really has room.
# The earlier waiter gated on the MeLoMIA-ND stamp alone and would have walked
# straight into MeLoMIA-TabPFN, which holds ~44 GB of the 49 GB card.  TabPFN's
# memory_saving_mode="auto" shrinks its batches when the card is busy, so it
# tolerates us starting beside it; the reverse does not hold.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
# 35 GB, three checks 5 min apart.  A TabSyn fit needs about 11 GB and is NOT
# adaptive, so it must not start into a card that MeLoMIA-TabPFN is about to
# grow back into; TabPFN itself shrinks to fit, so the asymmetry is deliberate.
need=35000
ok=0
while [ $ok -lt 3 ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
  if [ "${free:-0}" -ge "$need" ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 300
done
echo "### [$(date -u +'%m-%d %H:%M')] gpu0 SOTA worker starting (${free} MiB free)" \
  | tee -a logs/sota_new/progress.log
GPU=0 CORES=20-21,44-45 bash scripts/queue_sota_new_cohorts.sh
