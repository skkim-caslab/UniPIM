read_liberty ../libs/asap7.lib
# 해당 Granularity의 합성된 넷리스트 읽기
read_verilog synthesized_dense_stackpim.v
link_design dense_stackpim_spmv
read_sdc ../config/constraints_940MHz.sdc
# STA 결과를 해당 Granularity의 out 파일에 이어서(Append) 쓰기
report_checks -path_delay max >> ../../../data/synthesis/int8/dense_stackpim_64.out
report_power >> ../../../data/synthesis/int8/dense_stackpim_64.out

