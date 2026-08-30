package edu.tamu.cscedrl.visualizer;

import com.azure.storage.blob.BlobContainerClient;
import com.azure.storage.blob.BlobContainerClientBuilder;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

@Service
public class AzureArchiveService {
    private final String connectionString;
    private final String containerName;
    private final Path resultsDir;

    public AzureArchiveService(
        @Value("${visualizer.azure-connection-string:}") String connectionString,
        @Value("${visualizer.azure-container:cscedrl-replays}") String containerName,
        @Value("${visualizer.results-dir}") String resultsDir
    ) {
        this.connectionString = connectionString == null ? "" : connectionString.trim();
        this.containerName = containerName;
        this.resultsDir = Path.of(resultsDir).toAbsolutePath().normalize();
    }

    public Map<String, Object> archive(String runId) {
        if (connectionString.isBlank()) {
            throw new IllegalStateException(
                "AZURE_STORAGE_CONNECTION_STRING is not configured"
            );
        }
        Path runDir = resultsDir.resolve(runId).normalize();
        if (!runDir.startsWith(resultsDir) || !Files.isDirectory(runDir)) {
            throw new IllegalArgumentException("Unknown run: " + runId);
        }

        BlobContainerClient container = new BlobContainerClientBuilder()
            .connectionString(connectionString)
            .containerName(containerName)
            .buildClient();
        if (!container.exists()) {
            container.create();
        }

        int uploaded = 0;
        for (String relative : new String[] {
            "replay/events.jsonl",
            "replay/replay_manifest.json",
            "run_manifest.json",
            "selection_plan.json",
            "final/final_summary.json",
            "final/outperformance_verdict.json"
        }) {
            Path source = runDir.resolve(relative);
            if (!Files.isRegularFile(source)) {
                continue;
            }
            container.getBlobClient(runId + "/" + relative)
                .uploadFromFile(source.toString(), true);
            uploaded += 1;
        }

        Map<String, Object> result = new LinkedHashMap<>();
        result.put("runId", runId);
        result.put("container", containerName);
        result.put("uploadedFiles", uploaded);
        return result;
    }
}
