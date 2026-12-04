# 940 MHz constraint for purely combinational modules (bitmap_ffo): the inputs
# are launched by the clock so that OpenSTA reports an input-to-output path.
create_clock -name clk -period 1.0638 [get_ports clk]
set_input_delay -clock clk 0 [delete_from_list [all_inputs] [get_ports {clk rst_n}]]
set_false_path -from [get_ports rst_n]
set_output_delay -clock clk 2 [all_outputs]
set_load 1 [all_outputs]
