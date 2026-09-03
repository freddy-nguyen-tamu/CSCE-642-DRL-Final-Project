package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.Stream;

@Component
public class ReplayFileScanner {
    private final Path resultsDir;
    private final ObjectMapper objectMapper;
    private final TrainingEventService eventService;
    private final Map<Path, Long> offsets = new ConcurrentHashMap<>();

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
        long offset = offsets.getOrDefault(path, 0L);
        try (RandomAccessFile reader = new RandomAccessFile(path.toFile(), "r")) {
            if (reader.length() < offset) {
                offset = 0L;
            }
            reader.seek(offset);

            String line;
            while ((line = reader.readLine()) != null) {
                long nextOffset = reader.getFilePointer();
                if (line.isBlank()) {
                    offset = nextOffset;
                    continue;
                }

                String utf8Line = new String(
                    line.getBytes(StandardCharsets.ISO_8859_1),
                    StandardCharsets.UTF_8
                );
                try {
                    JsonNode event = objectMapper.readTree(utf8Line);
                    eventService.ingest(event);
                    offset = nextOffset;
                } catch (IOException | RuntimeException ignored) {
                    // Keep the previous offset so a partial or transiently invalid
                    // line is retried instead of silently skipped.
                    break;
                }
            }
            offsets.put(path, offset);
        } catch (IOException ignored) {
            // The next scheduled scan retries.
        }
    }
}
