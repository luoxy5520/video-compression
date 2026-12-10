"""Insert a read-only, single-thread macroblock trace into Ubuntu's x264 source."""
import difflib
import os
import subprocess
from pathlib import Path

from preflight81 import ROOT
CODEC = ROOT / "codec"
SRC = CODEC / "x264-0.164.3108+git31e19f9"
target = SRC / "encoder/encoder.c"
original = target.read_text()
anchor = "        x264_macroblock_cache_save( h );"
snippet = r'''
        /* Diagnostic runs use one encoder thread and one fresh process per video. */
        if( getenv("DIT81_MB_TRACE") )
        {
            static FILE *trace;
            if( !trace ) trace = fopen(getenv("DIT81_MB_TRACE"), "wb");
            if( !trace ) abort();
            int nnz=0;
            int64_t energy=0;
            #define COUNT_COEFF(x) do { int64_t c=(x); nnz += c!=0; energy += c*c; } while(0)
            if( h->mb.i_type == I_16x16 && h->mb.cache.non_zero_count[x264_scan8[LUMA_DC]] )
                for( int i=0; i<16; i++ ) COUNT_COEFF(h->dct.luma16x16_dc[0][i]);
            for( int j=0; j<4; j++ )
            {
                if( !(h->mb.i_cbp_luma & (1<<j)) || IS_SKIP(h->mb.i_type) || h->mb.i_type == I_PCM ) continue;
                if( h->mb.b_transform_8x8 && h->mb.i_type != I_16x16 )
                    for( int i=0; i<64; i++ ) COUNT_COEFF(h->dct.luma8x8[j][i]);
                else
                    for( int a=4*j; a<4*j+4; a++ )
                        if( h->mb.cache.non_zero_count[x264_scan8[a]] )
                            for( int i=(h->mb.i_type == I_16x16); i<16; i++ ) COUNT_COEFF(h->dct.luma4x4[a][i]);
            }
            #undef COUNT_COEFF
            int64_t row[7]={h->fenc->i_frame,i_mb_y,i_mb_x,mb_size,h->mb.i_type,nnz,energy};
            if( fwrite(row,sizeof(row),1,trace) != 1 ) abort();
        }
'''
if snippet not in original:
    assert original.count(anchor) == 1
    patched = original.replace(anchor, snippet + "\n" + anchor)
    (CODEC / "trace.patch").write_text("".join(difflib.unified_diff(
        original.splitlines(True), patched.splitlines(True), "a/encoder/encoder.c", "b/encoder/encoder.c")))
    target.write_text(patched)
env = dict(os.environ, PATH=str(CODEC / "tools/usr/bin") + ":" + os.environ["PATH"])
subprocess.run(["./configure", "--enable-shared", "--disable-cli", "--bit-depth=all",
                "--enable-pic", "--prefix=" + str(CODEC / "install")], cwd=SRC, env=env, check=True)
subprocess.run(["make", "-j4"], cwd=SRC, env=env, check=True)
subprocess.run(["make", "install-lib-shared"], cwd=SRC, env=env, check=True)
