package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVPrinter;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.io.StringWriter;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicBoolean;

@RestController
@RequestMapping("/api")
public class TrainingController {
    private final TrainingEventService eventService;
    private final RunArtifactService artifactService;
    private final AzureArchiveService azureArchiveService;
    private final JiraIntegrationService jiraIntegrationService;

    public TrainingController(
        TrainingEventService eventService,
        RunArtifactService artifactService,
        AzureArchiveService azureArchiveService,
        JiraIntegrationService jiraIntegrationService
    ) {
        this.eventService = eventService;
        this.artifactService = artifactService;
        this.azureArchiveService = azureArchiveService;
        this.jiraIntegrationService = jiraIntegrationService;
    }

    @GetMapping("/health")
    public Map<String, Object> health() {
        return Map.of("status", "ok", "service", "cscedrl-training-visualizer");
    }

    @GetMapping("/runs")
    public List<Map<String, Object>> runs() {
        return eventService.listRuns();
    }

    @GetMapping("/runs/{runId}/artifacts")
    public Map<String, Object> artifacts(@PathVariable String runId) {
        return artifactService.readArtifacts(runId);
    }

    @GetMapping("/runs/{runId}/events")
    public List<Map<String, Object>> events(
        @PathVariable String runId,
        @RequestParam(defaultValue = "0") long afterSequence,
        @RequestParam(defaultValue = "1000") int limit
    ) {
        return eventService.listEvents(runId, afterSequence, limit);
    }

    @GetMapping("/runs/{runId}/replay")
    public List<Map<String, Object>> replay(@PathVariable String runId) {
        return eventService.replay(runId);
    }

    @GetMapping(value = "/runs/{runId}/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter stream(
        @PathVariable String runId,
        @RequestParam(defaultValue = "0") long afterSequence
    ) {
        SseEmitter emitter = new SseEmitter(Duration.ofHours(12).toMillis());
        AtomicBoolean closed = new AtomicBoolean(false);
        emitter.onCompletion(() -> closed.set(true));
        emitter.onTimeout(() -> closed.set(true));
        emitter.onError(error -> closed.set(true));

        CompletableFuture.runAsync(() -> {
            long cursor = afterSequence;
            try {
                while (!closed.get()) {
                    List<Map<String, Object>> batch = eventService.listEvents(
                        runId,
                        cursor,
                        500
                    );
                    for (Map<String, Object> event : batch) {
                        Object sequence = event.get("sequence");
                        if (sequence instanceof Number number) {
                            cursor = number.longValue();
                        }
                        emitter.send(
                            SseEmitter.event()
                                .id(String.valueOf(cursor))
                                .name("training-event")
                                .data(event)
                        );
                    }
                    Thread.sleep(batch.isEmpty() ? 750L : 50L);
                }
            } catch (Exception exc) {
                emitter.completeWithError(exc);
            }
        });
        return emitter;
    }

    @PostMapping("/ingest")
    public Map<String, Object> ingest(@RequestBody JsonNode event) {
        boolean inserted = eventService.ingest(event);
        return Map.of("inserted", inserted);
    }

    @GetMapping(value = "/runs/{runId}/events.csv", produces = "text/csv")
    public ResponseEntity<String> exportCsv(@PathVariable String runId) throws IOException {
        List<Map<String, Object>> events = eventService.replay(runId);
        StringWriter writer = new StringWriter();
        try (CSVPrinter printer = new CSVPrinter(
            writer,
            CSVFormat.DEFAULT.builder()
                .setHeader(
                    "sequence",
                    "occurred_at_utc",
                    "event_type",
                    "phase",
                    "algorithm",
                    "seed",
                    "timestep",
                    "latest_reward",
                    "mean_reward_100",
                    "sharpe_ratio",
                    "portfolio_value",
                    "drawdown"
                )
                .build()
        )) {
            for (Map<String, Object> event : events) {
                printer.printRecord(
                    event.get("sequence"),
                    event.get("occurred_at_utc"),
                    event.get("event_type"),
                    event.get("phase"),
                    event.get("algorithm"),
                    event.get("seed"),
                    event.get("timestep"),
                    event.get("latest_reward"),
                    event.get("mean_reward_100"),
                    event.get("sharpe_ratio"),
                    event.get("portfolio_value"),
                    event.get("drawdown")
                );
            }
        }
        return ResponseEntity.ok()
            .header(
                HttpHeaders.CONTENT_DISPOSITION,
                "attachment; filename=\"" + runId + "-events.csv\""
            )
            .body(writer.toString());
    }

    @PostMapping("/runs/{runId}/archive")
    public Map<String, Object> archive(@PathVariable String runId) {
        return azureArchiveService.archive(runId);
    }

    @PostMapping("/runs/{runId}/jira")
    public Map<String, Object> createJiraIssue(@PathVariable String runId) {
        return jiraIntegrationService.createExperimentIssue(
            runId,
            artifactService.finalClaim(runId)
        );
    }
}
