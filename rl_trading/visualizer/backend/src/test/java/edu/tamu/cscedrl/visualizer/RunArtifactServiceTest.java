package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class RunArtifactServiceTest {
    @TempDir
    Path tempDir;

    @Test
    void readsReplayAndFinalArtifactsWithoutLeavingResultsRoot() throws Exception {
        Path run = tempDir.resolve("demo");
        Files.createDirectories(run.resolve("final"));
        Files.createDirectories(run.resolve("replay"));
        Files.writeString(run.resolve("run_manifest.json"), "{\"status\":\"complete\"}");
        Files.writeString(run.resolve("final/final_summary.json"), "{\"claim\":\"SUPPORTED\"}");
        Files.writeString(run.resolve("replay/replay_manifest.json"), "{\"event_count\":10}");

        RunArtifactService service = new RunArtifactService(
            tempDir.toString(),
            new ObjectMapper()
        );
        Map<String, Object> result = service.readArtifacts("demo");

        assertThat(result.get("runId")).isEqualTo("demo");
        assertThat(service.finalClaim("demo")).isEqualTo("SUPPORTED");
        assertThatThrownBy(() -> service.readArtifacts("../outside"))
            .isInstanceOf(IllegalArgumentException.class);
    }
}
