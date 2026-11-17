# Shared by the run_*.sh scripts: parameter tables and the functions that run a sweep.
#
# A block of a script sets the arrays NETS, CONNS, GS, I0S (and INPUTS, TARGETS
# where needed) and calls one sweep_* function. The function prints one command
# line per parameter combination and runs NUM_PARALLEL of them at a time.
# DRY_RUN=1 ./run_x.sh prints the command lines instead of running them.

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}

# Everything a run_*.sh script prints also goes to logs/<script name>.log.
if [[ $0 == *.sh && -z ${DRY_RUN:-} ]]; then
    mkdir -p logs
    exec > >(tee -a "logs/$(basename "$0" .sh).log") 2>&1
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') $0 started ==="
fi

# coupling strengths g (nA); the third and tenth values of G14 are sqrt(0.02) and sqrt(3)
G18=(0 0.1 0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2 2.5 3 3.5 4 5 6)
G16=(0.1 0.15 0.2 0.3 0.4 0.6 0.8 1.2 1.7 2.4 3.4 5 7 10 14 20)

# frequency sets: SET_F[number] = frequencies (Hz), SET_ID[number] = seed id.
# The order of the frequencies matters: phases are drawn in that order.
# broadband sets
SET_F[1]=4,8,12,16,20,24,28,32,36,40,44,48,52;        SET_ID[1]=0
SET_F[2]=55,6,38,24,40,11,20,18,41,4,7,17,25,37,29;   SET_ID[2]=0
SET_F[3]=7,12,19,41,26,45,42,9,46,28;                 SET_ID[3]=0
SET_F[4]=16,4,12,8,15;                                SET_ID[4]=0
# slow inputs
SET_F[10]=16,12,24;  SET_ID[10]=0;      SET_F[11]=20,28,4;   SET_ID[11]=1
SET_F[12]=12,20,8;   SET_ID[12]=2;      SET_F[13]=16,28,12;  SET_ID[13]=3
SET_F[14]=20,28,24;  SET_ID[14]=4;      SET_F[15]=12,28,4;   SET_ID[15]=6
SET_F[16]=8,12,24;   SET_ID[16]=7;      SET_F[17]=16,8,4;    SET_ID[17]=19
SET_F[18]=24,4,16;   SET_ID[18]=21;     SET_F[19]=28,8,16;   SET_ID[19]=24
SET_F[20]=4,8,24;    SET_ID[20]=34;     SET_F[21]=24,20,12;  SET_ID[21]=38
SET_F[22]=8,28,12;   SET_ID[22]=42;     SET_F[23]=8,16,28;   SET_ID[23]=48
SET_F[24]=20,28,24;  SET_ID[24]=55;     SET_F[25]=8,4,16;    SET_ID[25]=106
SET_F[26]=20,28,4;   SET_ID[26]=115;    SET_F[27]=24,16,12;  SET_ID[27]=154
SET_F[28]=8,24,4;    SET_ID[28]=201;    SET_F[29]=8,4,12;    SET_ID[29]=210
# fast inputs
SET_F[30]=54,66,58;  SET_ID[30]=0;      SET_F[31]=62,50,54;  SET_ID[31]=1
SET_F[32]=50,58,70;  SET_ID[32]=2;      SET_F[33]=58,66,54;  SET_ID[33]=3
SET_F[34]=62,50,66;  SET_ID[34]=4;      SET_F[35]=66,62,70;  SET_ID[35]=5
SET_F[36]=58,70,62;  SET_ID[36]=11;     SET_F[37]=50,62,54;  SET_ID[37]=13
SET_F[38]=54,62,50;  SET_ID[38]=15;     SET_F[39]=70,66,54;  SET_ID[39]=29
SET_F[40]=70,50,66;  SET_ID[40]=31;     SET_F[41]=62,70,50;  SET_ID[41]=34
SET_F[42]=58,54,66;  SET_ID[42]=37;     SET_F[43]=50,70,54;  SET_ID[43]=50
SET_F[44]=58,66,54;  SET_ID[44]=68;     SET_F[45]=50,62,66;  SET_ID[45]=84
SET_F[46]=62,70,54;  SET_ID[46]=183;    SET_F[47]=58,54,66;  SET_ID[47]=452
SET_F[48]=70,58,50;  SET_ID[48]=903;    SET_F[49]=66,62,58;  SET_ID[49]=2989
# slow targets
SET_F[50]=20,12,16;  SET_ID[50]=0;      SET_F[51]=20,24,4;   SET_ID[51]=1
SET_F[52]=28,16,24;  SET_ID[52]=5;      SET_F[53]=28,8,4;    SET_ID[53]=7
SET_F[54]=4,12,24;   SET_ID[54]=11;     SET_F[55]=28,16,8;   SET_ID[55]=16
SET_F[56]=4,28,16;   SET_ID[56]=17;     SET_F[57]=24,28,8;   SET_ID[57]=19
SET_F[58]=20,12,16;  SET_ID[58]=21;     SET_F[59]=12,8,20;   SET_ID[59]=25
# fast targets
SET_F[70]=58,50,70;  SET_ID[70]=0;      SET_F[71]=66,70,58;  SET_ID[71]=1
SET_F[72]=62,50,66;  SET_ID[72]=7;      SET_F[73]=62,50,66;  SET_ID[73]=8
SET_F[74]=50,54,70;  SET_ID[74]=9;      SET_F[75]=54,62,70;  SET_ID[75]=15
SET_F[76]=58,66,54;  SET_ID[76]=28;     SET_F[77]=70,58,50;  SET_ID[77]=32
SET_F[78]=62,50,54;  SET_ID[78]=34;     SET_F[79]=66,62,54;  SET_ID[79]=61

# Component analysis: COMBO_n[i] = "frequencies (Hz)|phases (units of pi)|amplitudes (nA)"
# with n components; the frequencies are distinct multiples of 4 Hz, so the
# components are independent over 250 ms. Drawn once with
# numpy.random.default_rng(2026): frequencies from 4, 8, ..., 80 Hz without
# replacement, phases uniform in [0, 2), amplitudes uniform in [0.06, 0.24].
# 2 components
COMBO_2[0]="16 68|0.9 0.7|0.124 0.202" ;  COMBO_2[1]="52 60|0.4 1.3|0.114 0.234" ;  COMBO_2[2]="76 56|1.5 1|0.209 0.141"
COMBO_2[3]="40 52|0.6 0.5|0.155 0.138" ;  COMBO_2[4]="24 56|0.9 0.7|0.095 0.167" ;  COMBO_2[5]="28 4|0.6 0.4|0.217 0.204"
COMBO_2[6]="52 44|1.9 1.1|0.138 0.222" ;  COMBO_2[7]="4 28|1.4 0.6|0.107 0.186"  ;  COMBO_2[8]="36 20|1.2 0.4|0.192 0.159"
COMBO_2[9]="40 80|0.7 0.8|0.149 0.145" ;  COMBO_2[10]="4 56|0.8 0|0.203 0.153"   ;  COMBO_2[11]="64 44|1 0.2|0.223 0.238"
COMBO_2[12]="8 28|1.5 0.6|0.162 0.135" ;  COMBO_2[13]="28 16|1.9 1.8|0.172 0.089";  COMBO_2[14]="76 8|0.6 0.6|0.181 0.148"
COMBO_2[15]="8 4|0 1.2|0.148 0.168"    ;  COMBO_2[16]="36 48|1.8 0.4|0.23 0.202" ;  COMBO_2[17]="68 48|1.3 1.1|0.225 0.102"
COMBO_2[18]="60 48|0.3 1.2|0.133 0.198";  COMBO_2[19]="28 64|1.2 1.7|0.173 0.118";  COMBO_2[20]="4 56|1.3 0.3|0.11 0.066"
COMBO_2[21]="36 28|1.1 0.5|0.153 0.179";  COMBO_2[22]="76 72|0.6 0.6|0.081 0.179";  COMBO_2[23]="28 24|0.9 1.1|0.233 0.186"
COMBO_2[24]="60 44|0.4 1.3|0.189 0.212";  COMBO_2[25]="76 68|1.4 1.2|0.134 0.078";  COMBO_2[26]="32 4|0.4 0.2|0.126 0.078"
COMBO_2[27]="64 76|1.8 0.6|0.165 0.103";  COMBO_2[28]="56 52|1.6 0.8|0.093 0.196";  COMBO_2[29]="12 72|0.9 0.5|0.201 0.126"
COMBO_2[30]="4 80|0.1 0.2|0.144 0.097" ;  COMBO_2[31]="16 76|1.1 1.9|0.229 0.073";  COMBO_2[32]="72 68|1.6 0.6|0.189 0.189"
COMBO_2[33]="16 20|2 0.6|0.173 0.193"  ;  COMBO_2[34]="8 56|0.6 0.3|0.159 0.143" ;  COMBO_2[35]="52 60|1.3 1|0.223 0.092"
COMBO_2[36]="68 24|1.5 1.3|0.097 0.194";  COMBO_2[37]="28 40|1.5 0.2|0.098 0.221";  COMBO_2[38]="72 16|1.1 0.5|0.135 0.064"
COMBO_2[39]="8 16|0.5 1.8|0.166 0.092" ;  COMBO_2[40]="12 36|1.3 1.1|0.136 0.116";  COMBO_2[41]="40 44|2 1.1|0.22 0.063"
COMBO_2[42]="4 20|1.1 1|0.126 0.113"   ;  COMBO_2[43]="68 60|0.7 0.9|0.2 0.23"   ;  COMBO_2[44]="80 68|0.3 0|0.149 0.074"
COMBO_2[45]="68 40|0.5 2|0.089 0.08"   ;  COMBO_2[46]="76 4|1.5 0.7|0.228 0.236" ;  COMBO_2[47]="48 36|2 1|0.139 0.201"
COMBO_2[48]="24 52|1 0|0.218 0.158"    ;  COMBO_2[49]="8 16|1.9 2|0.193 0.138"
# 3 components
COMBO_3[0]="12 48 44|0.7 0.8 1.5|0.091 0.081 0.186" ;  COMBO_3[1]="8 12 72|1.5 2 1|0.199 0.135 0.124"
COMBO_3[2]="20 24 72|1 0.2 0.3|0.152 0.187 0.194"   ;  COMBO_3[3]="40 56 28|1.1 0.4 0.6|0.162 0.131 0.143"
COMBO_3[4]="32 4 8|1 1.8 1.7|0.095 0.132 0.155"     ;  COMBO_3[5]="44 8 64|1.7 1.7 0.8|0.187 0.153 0.195"
COMBO_3[6]="60 28 24|1.6 0.6 1.8|0.132 0.183 0.188" ;  COMBO_3[7]="68 64 36|0.9 1.9 1.9|0.222 0.224 0.086"
COMBO_3[8]="12 52 20|1.1 0.4 0.3|0.201 0.087 0.191" ;  COMBO_3[9]="8 40 12|0 1.3 0.6|0.144 0.112 0.153"
COMBO_3[10]="52 20 40|1.6 1.9 0.8|0.217 0.077 0.239";  COMBO_3[11]="36 56 20|0.2 1.7 1|0.233 0.086 0.221"
COMBO_3[12]="68 28 16|0.1 1.1 0.9|0.069 0.138 0.115";  COMBO_3[13]="20 76 48|1.2 0.3 1.5|0.127 0.168 0.128"
COMBO_3[14]="52 8 28|1.7 1.2 1.2|0.099 0.106 0.131" ;  COMBO_3[15]="4 24 72|1.3 0.6 1.4|0.073 0.193 0.099"
COMBO_3[16]="68 32 12|0.8 0.1 1.5|0.161 0.075 0.163";  COMBO_3[17]="40 4 52|1.2 1.6 0.6|0.102 0.12 0.071"
COMBO_3[18]="4 72 16|0.1 0.2 1.9|0.082 0.086 0.201" ;  COMBO_3[19]="28 44 4|0.8 1.4 0.9|0.206 0.149 0.112"
COMBO_3[20]="64 16 4|1.2 1.2 1.9|0.076 0.097 0.179" ;  COMBO_3[21]="80 16 28|1.8 1.5 0.4|0.077 0.212 0.163"
COMBO_3[22]="4 60 72|0.3 0.8 1.4|0.061 0.131 0.133" ;  COMBO_3[23]="36 20 56|1.8 0.7 1.7|0.209 0.219 0.107"
COMBO_3[24]="64 8 36|0.4 1 0.2|0.232 0.062 0.149"   ;  COMBO_3[25]="52 68 32|1.2 1.1 1.5|0.186 0.209 0.203"
COMBO_3[26]="20 48 76|0.3 1.7 0.5|0.221 0.115 0.07" ;  COMBO_3[27]="24 8 60|0.2 0.9 1.6|0.134 0.149 0.24"
COMBO_3[28]="24 56 20|1 1.2 1.1|0.081 0.189 0.224"  ;  COMBO_3[29]="76 52 72|0.7 1.4 1.9|0.236 0.111 0.228"
COMBO_3[30]="8 56 36|2 1.5 0.3|0.157 0.08 0.19"     ;  COMBO_3[31]="16 48 28|1.7 1.5 0.2|0.197 0.157 0.094"
COMBO_3[32]="80 24 28|1.8 0.2 0.9|0.212 0.168 0.214";  COMBO_3[33]="48 64 24|1 1 1.8|0.124 0.102 0.195"
COMBO_3[34]="80 60 32|1.3 1.3 1.9|0.189 0.232 0.174";  COMBO_3[35]="48 72 40|0.5 1.1 0.1|0.09 0.188 0.182"
COMBO_3[36]="4 72 40|0.8 1.2 0.3|0.215 0.107 0.127" ;  COMBO_3[37]="48 8 36|2 0.4 0.3|0.086 0.199 0.129"
COMBO_3[38]="40 72 20|1.5 1 0.8|0.206 0.152 0.223"  ;  COMBO_3[39]="40 20 4|1.3 1.8 0.2|0.205 0.183 0.215"
COMBO_3[40]="44 12 48|0.6 0.1 1.5|0.206 0.209 0.141";  COMBO_3[41]="60 80 48|0.6 1.5 1.9|0.123 0.109 0.165"
COMBO_3[42]="8 68 76|1.8 1.4 1.4|0.092 0.121 0.206" ;  COMBO_3[43]="52 36 72|0.1 0.4 1.2|0.226 0.13 0.202"
COMBO_3[44]="12 36 8|1 0.9 1.8|0.101 0.226 0.225"   ;  COMBO_3[45]="80 4 68|1.1 1.4 1.1|0.114 0.238 0.064"
COMBO_3[46]="48 20 44|0.6 2 1.6|0.2 0.163 0.131"    ;  COMBO_3[47]="4 72 24|0.7 0.2 0.2|0.107 0.149 0.199"
COMBO_3[48]="48 44 76|1.7 0.9 1.2|0.226 0.074 0.17" ;  COMBO_3[49]="64 60 32|1.5 1.7 1.5|0.157 0.19 0.188"
# 5 components
COMBO_5[0]="20 64 28 4 76|0.5 0.8 1.2 1 0.8|0.074 0.237 0.063 0.226 0.066"    ;  COMBO_5[1]="64 8 72 40 20|0.2 1.7 1.3 1.9 2|0.196 0.205 0.233 0.189 0.17"
COMBO_5[2]="20 56 8 36 40|0.3 0.8 0.6 1.3 2|0.108 0.206 0.127 0.19 0.076"     ;  COMBO_5[3]="44 4 48 52 40|1 1.7 1.4 0.3 1.7|0.102 0.073 0.075 0.201 0.211"
COMBO_5[4]="60 76 28 4 12|1.3 1.9 1 0.5 1.9|0.069 0.165 0.227 0.194 0.169"    ;  COMBO_5[5]="36 40 16 24 72|1.1 1.5 1.9 1.3 1.4|0.213 0.16 0.112 0.203 0.208"
COMBO_5[6]="4 68 60 32 12|1 0.4 2 1.5 0.8|0.203 0.104 0.111 0.2 0.185"        ;  COMBO_5[7]="80 76 60 32 68|1.5 1.7 1.8 2 0.6|0.211 0.24 0.11 0.061 0.086"
COMBO_5[8]="16 52 48 64 56|1.5 0.4 1.5 0.1 1.2|0.123 0.179 0.22 0.118 0.231"  ;  COMBO_5[9]="36 32 24 16 76|0.1 1.7 0 1.3 1.2|0.166 0.143 0.072 0.095 0.185"
COMBO_5[10]="36 12 40 24 64|1.2 1.9 0.9 0.6 0.7|0.163 0.219 0.191 0.122 0.129";  COMBO_5[11]="48 52 76 4 12|1.5 0.3 1.6 0.3 0.2|0.16 0.201 0.171 0.169 0.077"
COMBO_5[12]="80 40 76 64 4|0.9 0.9 1.4 1.7 1.6|0.098 0.101 0.137 0.126 0.189" ;  COMBO_5[13]="80 76 16 72 40|1.7 1.5 1.6 2 1.4|0.177 0.198 0.174 0.232 0.133"
COMBO_5[14]="8 4 36 28 80|0.7 2 0.3 0.5 1.6|0.13 0.139 0.096 0.088 0.215"     ;  COMBO_5[15]="56 64 44 40 60|1.8 1.8 1.2 1.4 0.1|0.122 0.162 0.14 0.115 0.187"
COMBO_5[16]="20 36 72 56 68|1.5 0.8 0.7 1.3 1.9|0.184 0.063 0.066 0.098 0.124";  COMBO_5[17]="76 12 32 80 52|0.3 0.6 1.1 0.8 0.2|0.195 0.235 0.102 0.1 0.196"
COMBO_5[18]="32 64 4 68 60|1 0.3 1.8 0.8 0.7|0.202 0.207 0.063 0.159 0.123"   ;  COMBO_5[19]="72 60 48 40 28|1.8 1.3 1.1 0.2 0.5|0.204 0.084 0.229 0.231 0.175"
COMBO_5[20]="36 68 16 24 72|1.2 1.6 0.5 0.5 0.9|0.205 0.077 0.186 0.164 0.188";  COMBO_5[21]="72 8 80 12 76|0 1.4 0.6 0.8 1.8|0.131 0.156 0.171 0.062 0.184"
COMBO_5[22]="68 40 32 52 16|0.5 0.4 1.3 0.1 2|0.186 0.108 0.169 0.07 0.18"    ;  COMBO_5[23]="64 60 72 36 68|1.3 0.6 1.9 1.1 1.1|0.197 0.219 0.143 0.161 0.074"
COMBO_5[24]="68 48 64 12 56|1.2 0.6 0.7 1.3 1.4|0.087 0.14 0.21 0.21 0.186"   ;  COMBO_5[25]="48 60 56 4 72|0.1 0.2 1.2 0 1.7|0.094 0.207 0.124 0.079 0.127"
COMBO_5[26]="80 16 56 4 12|1.1 0.1 0.1 1.2 0.7|0.113 0.089 0.196 0.23 0.126"  ;  COMBO_5[27]="72 24 56 28 16|1.6 0.2 1.6 0.1 1.1|0.198 0.121 0.218 0.197 0.175"
COMBO_5[28]="12 28 44 40 20|1.8 1 1.4 1.5 0.7|0.088 0.137 0.151 0.185 0.183"  ;  COMBO_5[29]="8 64 76 60 4|0.2 1 1.8 1.3 1|0.215 0.231 0.161 0.203 0.237"
COMBO_5[30]="52 44 4 24 48|0.5 1.8 1.8 0.3 1.5|0.186 0.143 0.132 0.118 0.189" ;  COMBO_5[31]="80 60 56 36 20|1.4 0.2 0.4 1.2 0|0.142 0.115 0.092 0.068 0.063"
COMBO_5[32]="24 80 52 72 12|1.2 1.1 1.3 1.7 0.8|0.18 0.098 0.201 0.156 0.074" ;  COMBO_5[33]="40 64 8 12 24|1 1.2 0.7 2 1.5|0.177 0.087 0.127 0.128 0.187"
COMBO_5[34]="12 16 8 48 76|0.2 0.2 0.8 0.9 1.9|0.18 0.1 0.183 0.062 0.194"    ;  COMBO_5[35]="20 24 52 64 56|1.1 0.1 0.1 0.5 0.2|0.112 0.219 0.115 0.119 0.21"
COMBO_5[36]="20 56 52 28 44|0.3 1.5 0.2 1.2 1.9|0.091 0.199 0.13 0.102 0.152" ;  COMBO_5[37]="36 64 12 16 48|1.6 1.8 1 1.8 1.8|0.148 0.08 0.126 0.194 0.161"
COMBO_5[38]="40 20 32 16 68|1 0.7 1 1.1 2|0.183 0.109 0.135 0.08 0.124"       ;  COMBO_5[39]="60 36 68 12 56|1.2 0.1 0.3 0.8 1.8|0.188 0.1 0.114 0.068 0.175"
COMBO_5[40]="12 4 68 32 52|1 1.4 0.5 1.4 0.5|0.12 0.111 0.139 0.099 0.169"    ;  COMBO_5[41]="52 44 48 32 20|1.9 1.7 1.9 1.8 1.8|0.237 0.232 0.124 0.084 0.227"
COMBO_5[42]="68 16 24 44 4|1.3 1.7 0.3 1.8 1.4|0.226 0.122 0.224 0.093 0.191" ;  COMBO_5[43]="68 60 8 48 20|1.2 0.6 1.8 1.7 1.9|0.176 0.099 0.168 0.151 0.151"
COMBO_5[44]="32 20 24 60 4|0.9 1.4 1 0.9 0.3|0.102 0.118 0.087 0.106 0.133"   ;  COMBO_5[45]="4 20 28 68 24|0.8 1.6 1.5 1.4 1.2|0.071 0.215 0.173 0.229 0.093"
COMBO_5[46]="80 56 12 72 8|0.4 1.3 0.7 1.6 1.3|0.191 0.112 0.064 0.134 0.189" ;  COMBO_5[47]="52 80 68 28 40|0.5 1.4 1.8 1.3 0.2|0.177 0.067 0.111 0.219 0.189"
COMBO_5[48]="28 16 72 56 44|1.7 1.5 0.2 0.9 0.1|0.111 0.111 0.144 0.119 0.102";  COMBO_5[49]="44 40 8 12 64|0.4 0.9 0.7 1.7 0.1|0.071 0.145 0.187 0.217 0.151"

# # slow inputs (4-28 Hz)
# SET_F[10]=12,20,8;   SET_ID[10]=13;      SET_F[11]=4,12,24;   SET_ID[11]=23
# SET_F[12]=4,8,16;    SET_ID[12]=34;      SET_F[13]=24,16,28;  SET_ID[13]=30
# SET_F[14]=16,20,24;  SET_ID[14]=4;       SET_F[15]=20,16,12;  SET_ID[15]=14
# SET_F[16]=20,24,28;  SET_ID[16]=34;      SET_F[17]=8,4,20;    SET_ID[17]=24
# SET_F[18]=28,8,24;   SET_ID[18]=16;      SET_F[19]=8,20,24;   SET_ID[19]=28
# SET_F[20]=28,12,16;  SET_ID[20]=24;      SET_F[21]=12,16,4;   SET_ID[21]=21
# SET_F[22]=8,16,12;   SET_ID[22]=10;      SET_F[23]=28,12,20;  SET_ID[23]=4
# SET_F[24]=4,16,20;   SET_ID[24]=20;      SET_F[25]=4,28,8;    SET_ID[25]=14
# SET_F[26]=20,28,4;   SET_ID[26]=39;      SET_F[27]=24,8,12;   SET_ID[27]=22
# SET_F[28]=28,4,24;   SET_ID[28]=2;       SET_F[29]=8,16,28;   SET_ID[29]=22
# # fast inputs (40-60 Hz)
# SET_F[30]=44,48,40;  SET_ID[30]=9;       SET_F[31]=52,44,40;  SET_ID[31]=15
# SET_F[32]=56,40,44;  SET_ID[32]=3;       SET_F[33]=60,44,40;  SET_ID[33]=13
# SET_F[34]=48,40,52;  SET_ID[34]=1;       SET_F[35]=40,56,48;  SET_ID[35]=23
# SET_F[36]=48,40,60;  SET_ID[36]=31;      SET_F[37]=56,40,52;  SET_ID[37]=16
# SET_F[38]=52,60,40;  SET_ID[38]=21;      SET_F[39]=60,40,56;  SET_ID[39]=17
# SET_F[40]=44,52,48;  SET_ID[40]=22;      SET_F[41]=48,56,44;  SET_ID[41]=15
# SET_F[42]=44,60,48;  SET_ID[42]=10;      SET_F[43]=56,52,44;  SET_ID[43]=21
# SET_F[44]=52,60,44;  SET_ID[44]=22;      SET_F[45]=56,44,60;  SET_ID[45]=4
# SET_F[46]=56,48,52;  SET_ID[46]=25;      SET_F[47]=60,48,52;  SET_ID[47]=37
# SET_F[48]=56,48,60;  SET_ID[48]=22;      SET_F[49]=56,52,60;  SET_ID[49]=7
# # slow targets for input 16
# SET_F[50]=4,8,16;    SET_ID[50]=0;       SET_F[51]=28,20,12;  SET_ID[51]=21
# SET_F[52]=8,16,12;   SET_ID[52]=5;       SET_F[53]=4,12,16;   SET_ID[53]=4
# SET_F[54]=4,20,8;    SET_ID[54]=12;      SET_F[55]=16,20,24;  SET_ID[55]=28
# SET_F[56]=20,12,8;   SET_ID[56]=0;       SET_F[57]=28,16,24;  SET_ID[57]=35
# SET_F[58]=4,28,24;   SET_ID[58]=17;      SET_F[59]=24,12,4;   SET_ID[59]=15
# # slow targets for input 26
# SET_F[60]=8,12,16;   SET_ID[60]=0;       SET_F[61]=24,4,28;   SET_ID[61]=36
# SET_F[62]=20,24,28;  SET_ID[62]=9;       SET_F[63]=16,4,12;   SET_ID[63]=32
# SET_F[64]=8,12,20;   SET_ID[64]=21;      SET_F[65]=8,24,20;   SET_ID[65]=32
# SET_F[66]=16,8,4;    SET_ID[66]=10;      SET_F[67]=12,24,8;   SET_ID[67]=0
# SET_F[68]=16,20,4;   SET_ID[68]=39;      SET_F[69]=8,4,28;    SET_ID[69]=37
# # fast targets for input 48
# SET_F[70]=40,44,52;  SET_ID[70]=0;       SET_F[71]=52,60,44;  SET_ID[71]=3
# SET_F[72]=44,40,60;  SET_ID[72]=39;      SET_F[73]=52,48,56;  SET_ID[73]=38
# SET_F[74]=60,52,48;  SET_ID[74]=20;      SET_F[75]=60,56,52;  SET_ID[75]=2
# SET_F[76]=56,44,40;  SET_ID[76]=13;      SET_F[77]=56,40,52;  SET_ID[77]=13
# SET_F[78]=48,56,44;  SET_ID[78]=33;      SET_F[79]=40,60,48;  SET_ID[79]=21
# # fast targets for input 33
# SET_F[80]=48,52,56;  SET_ID[80]=0;       SET_F[81]=48,60,52;  SET_ID[81]=15
# SET_F[82]=40,44,56;  SET_ID[82]=19;      SET_F[83]=60,40,56;  SET_ID[83]=16
# SET_F[84]=44,60,48;  SET_ID[84]=12;      SET_F[85]=44,60,56;  SET_ID[85]=14
# SET_F[86]=60,44,52;  SET_ID[86]=20;      SET_F[87]=52,56,40;  SET_ID[87]=5
# SET_F[88]=52,40,44;  SET_ID[88]=2;       SET_F[89]=48,40,44;  SET_ID[89]=8

# set_specs A NUMBER...: the multicomponent spec of each set, one per line.
# Usage: INPUTS=($(set_specs 0.25 {28..47}))
set_specs() {
    local A=$1 number
    shift
    for number in "$@"; do
        echo "multicomponent:f=${SET_F[$number]},A=$A,id=${SET_ID[$number]}"
    done
}

# component_specs "F1 F2|P1 P2|A1 A2": the sinusoid spec of each component and the
# multicomponent spec of their sum, one per line. Frequencies in Hz, phases in
# units of pi, amplitudes in nA.
component_specs() {
    local freqs phases amps j
    IFS='|' read -r freqs phases amps <<< "$1"
    read -ra freqs <<< "$freqs"
    read -ra phases <<< "$phases"
    read -ra amps <<< "$amps"
    for j in "${!freqs[@]}"; do
        echo "sinusoid:f=${freqs[$j]},A=${amps[$j]},phase=${phases[$j]}"
    done
    (IFS=,; echo "multicomponent:f=${freqs[*]},phase=${phases[*]},A=${amps[*]}")
}

# The network arguments of every combination of NETS, CONNS, GS and I0S, one
# per line; g = 0 is skipped for structured (rank) connectivity.
networks() {
    local net conn g I0
    for net in "${NETS[@]}"; do
        for conn in "${CONNS[@]}"; do
            for g in "${GS[@]}"; do
                [[ $conn == rank* && $g == 0 ]] && continue
                for I0 in "${I0S[@]}"; do
                    echo "--net $net --conn $conn --g $g --I0 $I0"
                done
            done
        done
    done
}

# Runs one job, given as "INDEX<tab>TOTAL<tab>COMMAND LINE", and prints one line
# with its outcome and duration; a failure is also reported as "FAILED: <command line>".
run_job() {
    local index total command mark=✓ start=$SECONDS seconds
    IFS=$'\t' read -r index total command <<< "$1"
    eval "$command" || mark=✗
    seconds=$((SECONDS - start))
    echo "$mark $seconds" >> "$JOB_TIMES"
    echo "[$(date '+%F %T')] $mark Job $index/$total | $((seconds / 60))m $((seconds % 60))s | ${command:0:160}"
    [[ $mark == ✓ ]] || echo "FAILED: $command" >&2
}
export -f run_job

# Runs the command lines read from standard input, NUM_PARALLEL at a time, and
# prints a summary: jobs that succeeded and failed, and how long they took.
run_parallel() {
    local jobs i start=$SECONDS
    if [[ -n ${DRY_RUN:-} ]]; then
        cat
        return
    fi
    mapfile -t jobs
    export JOB_TIMES=$(mktemp)
    echo
    echo "[$(date '+%F %T')] ===== ${FUNCNAME[1]}: ${#jobs[@]} jobs, $NUM_PARALLEL in parallel ====="
    if ((${#jobs[@]} > 0)); then
        for i in "${!jobs[@]}"; do
            printf '%s\t%s\t%s\0' "$((i + 1))" "${#jobs[@]}" "${jobs[$i]}"
        done | xargs -0 -n 1 -P "$NUM_PARALLEL" bash -c 'run_job "$1"' _
    fi
    awk -v total="${#jobs[@]}" -v minutes="$(((SECONDS - start) / 60))" -v now="$(date '+%F %T')" '
        { n++; sum += $2; if ($1 == "✓") ok++
          if (n == 1 || $2 < min) min = $2
          if ($2 > max) max = $2 }
        END { printf "[%s] ===== done in %dm: ✓%d ✗%d / %d | per job: mean %ds, min %ds, max %ds =====\n",
                     now, minutes, ok, n - ok, total, (n ? sum / n : 0), min, max }' "$JOB_TIMES"
    rm -f "$JOB_TIMES"
}

# sweep_spontaneous [OPTIONS]: simulate_spontaneous.py for every network.
sweep_spontaneous() {
    local network
    networks | while read -r network; do
        echo "$PYTHON simulate_spontaneous.py $network $*"
    done | run_parallel
}

# sweep_transients: simulate_transient.py for every network.
sweep_transients() {
    local network
    networks | while read -r network; do
        echo "$PYTHON simulate_transient.py $network"
    done | run_parallel
}

# sweep_evoked [OPTIONS]: simulate_evoked.py for every network and every input.
sweep_evoked() {
    local network input
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            echo "$PYTHON simulate_evoked.py $network --input $input $*"
        done
    done | run_parallel
}

# sweep_decode: decode.py for every network, input and target.
# The target "same" stands for the input (encoding).
sweep_decode() {
    local network input target
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            for target in "${TARGETS[@]}"; do
                [[ $target == same ]] && target=$input
                echo "$PYTHON decode.py $network --input $input --target $target"
            done
        done
    done | run_parallel
}

# sweep_evoked_decode: for every network and input, one job that simulates,
# decodes every target and then deletes the spikes.
sweep_evoked_decode() {
    local network input target line
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            line="$PYTHON simulate_evoked.py $network --input $input"
            for target in "${TARGETS[@]}"; do
                [[ $target == same ]] && target=$input
                line+=" && $PYTHON decode.py $network --input $input --target $target"
            done
            echo "$line --delete_spikes"
        done
    done | run_parallel
}
