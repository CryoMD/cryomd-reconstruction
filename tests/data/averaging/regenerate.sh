#!/usr/bin/env bash
# Rebuild reference maps with Xmipp 3.25.06.0, using mdspace's default cubic interpolation.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for n in 7 8; do
    mkdir -p "$n"
    # Asymmetric voxel patterns with measurable density on every boundary.
    for j in 0 1; do
        awk -v n="$n" -v j="$j" 'BEGIN {
            for(z=0;z<n;z++) for(y=0;y<n;y++) for(x=0;x<n;x++)
                printf "%c",(x*17+y*39+z*13+x*y*3+y*z*5+j*(37+x*z*7))%251;
        }' > "$work/data.raw"
        output="$n/first.mrc"
        if [[ $j == 1 ]]; then output="$n/second.vol"; fi
        xmipp_image_convert -i "$work/data.raw#${n},${n},${n},0,uint8" -o "$output" -t vol --depth float
    done
    cat > "$n/particles.xmd" <<'XMD'
# XMIPP_STAR_1 *
data_particles
loop_
_image
_angleRot
_angleTilt
_anglePsi
_shiftX
_shiftY
_shiftZ
first.mrc 31 52 -17 0.75 -1.125 1.5
second.vol -23 77 19 -1 0.375 -0.5
XMD
    for direction in forward inverse; do
        flag=()
        first=(0.75 -1.125 1.5)
        second=(-1 0.375 -0.5)
        if [[ $direction == inverse ]]; then
            flag=(--inverse)
            first=(-0.75 1.125 -1.5)
            second=(1 -0.375 0.5)
        fi
        xmipp_transform_geometry -i "$n/first.mrc" -o "$work/a.vol" --rotate_volume euler 31 52 -17 --shift "${first[@]}" "${flag[@]}"
        xmipp_transform_geometry -i "$n/second.vol" -o "$work/b.vol" --rotate_volume euler -23 77 19 --shift "${second[@]}" "${flag[@]}"
        xmipp_image_operate -i "$work/b.vol" --plus "$work/a.vol" -o "$work/sum.vol"
        xmipp_image_operate -i "$work/sum.vol" --divide 2 -o "$work/mean.vol"
        xmipp_image_convert -i "$work/mean.vol" -o "$n/$direction.mrc" -t vol
    done
done
