# subir.sh rama "mensaje" nombre...  : pone r1/N.webp y gif1/N.gif en una rama nueva o existente del banco, sin tocar main
set -e; cd /home/user/wellcore-exercise-gifs-v2; R=$1; M=$2; shift 2; git fetch -q origin main; P=$(git rev-parse FETCH_HEAD); git fetch -q origin $R 2>/dev/null && P=$(git rev-parse FETCH_HEAD) || true
export GIT_INDEX_FILE=/tmp/ix.$$; git read-tree $P
git update-index --force-remove press-frances-con-barra-ez.webp press-frances-con-barra-ez.gif
for n in "$@"; do for x in webp gif; do d=/home/user/w/lote; [ $x = gif ] && d=/home/user/w/loteg; [ -f $d/$n.$x ] || { echo "sin $n.$x"; continue; }; git update-index --add --cacheinfo 100644,$(git hash-object -w $d/$n.$x),$n.$x; done; done
C=$(git commit-tree $(git write-tree --missing-ok) -p $P -m "$M"); rm -f $GIT_INDEX_FILE; unset GIT_INDEX_FILE; git push -q origin $C:refs/heads/$R; git update-ref refs/remotes/origin/$R $C; git log -1 --format='%H %an %ae %B' $C; git diff --stat $P $C | tail -3
