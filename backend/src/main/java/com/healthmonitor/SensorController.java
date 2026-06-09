@GetMapping("/sensor-data")
public List<Map<String, Object>> getSensorData(
        @RequestParam(defaultValue = "200") int limit) throws Exception {

    List<Map<String, Object>> data = new ArrayList<>();
    String csvPath = "../ml/data/sensor_data.csv";

    try (BufferedReader br = new BufferedReader(new FileReader(csvPath))) {
        String[] headers = br.readLine().split(",");
        String line;
        int count = 0;
        while ((line = br.readLine()) != null && count < limit) {
            String[] values = line.split(",");
            Map<String, Object> row = new LinkedHashMap<>();
            for (int i = 0; i < headers.length; i++) {
                row.put(headers[i].trim(), values[i].trim());
            }
            data.add(row);
            count++;
        }
    }
    return data;
}

@GetMapping("/stats")
public Map<String, Object> getStats() throws Exception {
    // Returns summary stats the dashboard can use
    List<Map<String, Object>> data = getSensorData(10000);
    long failures = data.stream()
        .filter(r -> "1".equals(r.get("machine_failure")))
        .count();
    Map<String, Object> stats = new LinkedHashMap<>();
    stats.put("total_records", data.size());
    stats.put("total_failures", failures);
    stats.put("failure_rate_pct", Math.round((double) failures / data.size() * 1000.0) / 10.0);
    return stats;
}
