package edu.tamu.cscedrl.visualizer;

import com.mongodb.client.MongoClient;
import com.mongodb.client.MongoClients;
import com.mongodb.client.MongoCollection;
import com.mongodb.client.model.Filters;
import com.mongodb.client.model.ReplaceOptions;
import jakarta.annotation.PreDestroy;
import org.bson.Document;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

@Component
public class MongoEventMirror {
    private final String uri;
    private final String database;
    private MongoClient client;

    public MongoEventMirror(
        @Value("${visualizer.mongodb-uri:}") String uri,
        @Value("${visualizer.mongodb-database:cscedrl}") String database
    ) {
        this.uri = uri == null ? "" : uri.trim();
        this.database = database;
    }

    public void mirror(String runId, long sequence, String json) {
        if (uri.isBlank()) {
            return;
        }
        if (client == null) {
            client = MongoClients.create(uri);
        }
        MongoCollection<Document> collection = client
            .getDatabase(database)
            .getCollection("training_events");
        Document document = Document.parse(json);
        document.put("run_id", runId);
        document.put("sequence", sequence);
        collection.replaceOne(
            Filters.and(
                Filters.eq("run_id", runId),
                Filters.eq("sequence", sequence)
            ),
            document,
            new ReplaceOptions().upsert(true)
        );
    }

    @PreDestroy
    public void close() {
        if (client != null) {
            client.close();
        }
    }
}
