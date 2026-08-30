package edu.tamu.cscedrl.visualizer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.Map;

@Service
public class JiraIntegrationService {
    private final String baseUrl;
    private final String email;
    private final String token;
    private final String projectKey;
    private final ObjectMapper objectMapper;
    private final HttpClient httpClient;

    public JiraIntegrationService(
        @Value("${visualizer.jira-base-url:}") String baseUrl,
        @Value("${visualizer.jira-email:}") String email,
        @Value("${visualizer.jira-api-token:}") String token,
        @Value("${visualizer.jira-project-key:}") String projectKey,
        ObjectMapper objectMapper
    ) {
        this.baseUrl = trimTrailingSlash(baseUrl);
        this.email = email == null ? "" : email.trim();
        this.token = token == null ? "" : token.trim();
        this.projectKey = projectKey == null ? "" : projectKey.trim();
        this.objectMapper = objectMapper;
        this.httpClient = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .build();
    }

    public Map<String, Object> createExperimentIssue(String runId, String claim) {
        if (baseUrl.isBlank() || email.isBlank() || token.isBlank() || projectKey.isBlank()) {
            throw new IllegalStateException(
                "JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, and JIRA_PROJECT_KEY are required"
            );
        }
        try {
            Map<String, Object> fields = new LinkedHashMap<>();
            fields.put("project", Map.of("key", projectKey));
            fields.put("summary", "CSCEDRL experiment " + runId);
            fields.put("description", Map.of(
                "type", "doc",
                "version", 1,
                "content", new Object[] {
                    Map.of(
                        "type", "paragraph",
                        "content", new Object[] {
                            Map.of(
                                "type", "text",
                                "text", "Frozen-test result: " + claim
                            )
                        }
                    )
                }
            ));
            fields.put("issuetype", Map.of("name", "Task"));
            String body = objectMapper.writeValueAsString(Map.of("fields", fields));
            String auth = Base64.getEncoder().encodeToString(
                (email + ":" + token).getBytes(StandardCharsets.UTF_8)
            );
            HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(baseUrl + "/rest/api/3/issue"))
                .timeout(Duration.ofSeconds(20))
                .header("Authorization", "Basic " + auth)
                .header("Accept", "application/json")
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();
            HttpResponse<String> response = httpClient.send(
                request,
                HttpResponse.BodyHandlers.ofString()
            );
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IllegalStateException(
                    "Jira returned HTTP " + response.statusCode() + ": " + response.body()
                );
            }
            JsonNode json = objectMapper.readTree(response.body());
            return Map.of(
                "runId", runId,
                "issueKey", json.path("key").asText(),
                "status", "created"
            );
        } catch (InterruptedException exc) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Jira request was interrupted", exc);
        } catch (Exception exc) {
            throw new IllegalStateException("Could not create Jira experiment issue", exc);
        }
    }

    private static String trimTrailingSlash(String value) {
        String result = value == null ? "" : value.trim();
        while (result.endsWith("/")) {
            result = result.substring(0, result.length() - 1);
        }
        return result;
    }
}
