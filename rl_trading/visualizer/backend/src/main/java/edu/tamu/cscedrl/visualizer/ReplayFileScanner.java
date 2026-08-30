package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;

@Component
public class ReplayFileScanner {
    private final Path resultsDir;
    private final ObjectMapper objectMapper;
    private final TrainingEventService eventService;

    public ReplayFileScanner(
        @Value("${visualizer.results-dir}") String resultsDir,
        ObjectMapper objectMapper,
        TrainingEventService eventService
    ) {
        this.resultsDir = Path.of(resultsDir).toAbsolutePath().normalize();
        this.objectMapper = objectMapper;
        this.eventService = eventService;
    }

    @Scheduled(fixedDelayString = "${visualizer.scan-ms:1000}")
    public void scan() {
        if (!Files.isDirectory(resultsDir)) {
            return;
        }
        try (Stream<Path> runs = Files.list(resultsDir)) {
            runs.filter(Files::isDirectory)
                .map(path -> path.resolve("replay").resolve("events.jsonl"))
                .filter(Files::isRegularFile)
                .forEach(this::ingestFile);
        } catch (IOException ignored) {
            // The next scheduled scan retries. Visualization cannot block training.
        }
    }

    private void ingestFile(Path path) {
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                JsonNode event = objectMapper.readTree(line);
                eventService.ingest(event);
            }
        } catch (IOException | RuntimeException ignored) {
            // A partially written final line or optional integration failure is retried.
        }
    }
}
