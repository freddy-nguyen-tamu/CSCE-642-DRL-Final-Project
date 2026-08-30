package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

@Service
public class RunArtifactService {
    private final Path resultsDir;
    private final ObjectMapper objectMapper;

    public RunArtifactService(
        @Value("${visualizer.results-dir}") String resultsDir,
        ObjectMapper objectMapper
    ) {
        this.resultsDir = Path.of(resultsDir).toAbsolutePath().normalize();
        this.objectMapper = objectMapper;
    }

    public Map<String, Object> readArtifacts(String runId) {
        Path runDir = safeRunDir(runId);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("runId", runId);
        addJson(result, "runManifest", runDir.resolve("run_manifest.json"));
        addJson(result, "selectionPlan", runDir.resolve("selection_plan.json"));
        addJson(result, "finalSummary", runDir.resolve("final/final_summary.json"));
        addJson(result, "verdict", runDir.resolve("final/outperformance_verdict.json"));
        addJson(result, "replayManifest", runDir.resolve("replay/replay_manifest.json"));
        return result;
    }

    public String finalClaim(String runId) {
        Object finalSummary = readArtifacts(runId).get("finalSummary");
        if (finalSummary instanceof Map<?, ?> map) {
            Object claim = map.get("claim");
            if (claim != null) {
                return String.valueOf(claim);
            }
        }
        return "Experiment result is not complete yet";
    }

    public Path safeRunDir(String runId) {
        if (runId == null || !runId.matches("[A-Za-z0-9._-]+")) {
            throw new IllegalArgumentException("Invalid run id");
        }
        Path runDir = resultsDir.resolve(runId).normalize();
        if (!runDir.startsWith(resultsDir) || !Files.isDirectory(runDir)) {
            throw new IllegalArgumentException("Unknown run: " + runId);
        }
        return runDir;
    }

    private void addJson(Map<String, Object> target, String key, Path path) {
        if (!Files.isRegularFile(path)) {
            target.put(key, null);
            return;
        }
        try {
            target.put(
                key,
                objectMapper.readValue(
                    path.toFile(),
                    new TypeReference<Map<String, Object>>() {}
                )
            );
        } catch (IOException exc) {
            throw new IllegalStateException("Could not read artifact " + path, exc);
        }
    }
}
