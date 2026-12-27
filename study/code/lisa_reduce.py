import json, sys, io, os, time
import numpy as np, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
sys.path.insert(0,'/tmp/lisa'); from part import fetch
ix=json.load(open('/tmp/lisa/prom_index.json')); i0,step=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('/tmp/lisa/red',exist_ok=True)
KEEP='up node_time_seconds node_boot_time_seconds node_load1 node_load5 node_load15 node_power_usage node_ambient_temp node_memory_MemFree_bytes node_memory_Active_bytes node_memory_Dirty_bytes node_memory_Percpu_bytes node_procs_blocked node_procs_running node_context_switches_total node_intr_total node_forks_total node_netstat_Tcp_RetransSegs node_netstat_Tcp_InErrs node_netstat_Udp_InErrors node_netstat_Icmp_InErrors node_hwmon_temp_celsius_min node_hwmon_temp_celsius_mean node_hwmon_temp_celsius_max node_thermal_zone_temp_max node_filesystem_avail_bytes_sum node_filesystem_device_error_sum node_disk_io_now_sum node_disk_written_bytes_total_sum_delta node_disk_read_bytes_total_sum_delta node_network_transmit_bytes_total_sum_delta node_network_receive_bytes_total_sum_delta node_network_receive_drop_total_sum_delta node_rapl_package_power_sum node_udp_queues_sum node_arp_entries_sum nvidia_gpu_temperature_celsius_max nvidia_gpu_fanspeed_percent_max nvidia_gpu_power_usage_milliwatts_sum nvidia_gpu_duty_cycle_mean nvidia_gpu_memory_used_bytes_sum timestamp_seconds_delta'.split()
for k in range(i0,len(ix['entries']),step):
    o=f'/tmp/lisa/red/{k:03d}.parquet'
    if os.path.exists(o): continue
    t=time.time(); raw=fetch(ix,k); tb=pq.read_table(io.BytesIO(raw),columns=['timestamp','node','timestamp_seconds']+KEEP,use_threads=False); del raw
    cols={'node':tb['node'].dictionary_encode(),'ts':pc.cast(pc.cast(tb['timestamp'],pa.timestamp('ms'),safe=False),pa.int64()),'tsec':tb['timestamp_seconds']}
    for c in KEEP: cols[c]=tb[c].cast(pa.float64() if c in ('node_time_seconds','node_boot_time_seconds') else pa.float32(),safe=False)
    pq.write_table(pa.table(cols),o+'.tmp',compression='zstd',compression_level=3); os.rename(o+'.tmp',o); print(k,tb.num_rows,round(time.time()-t,1),round(os.path.getsize(o)/1e6,1),flush=True)
