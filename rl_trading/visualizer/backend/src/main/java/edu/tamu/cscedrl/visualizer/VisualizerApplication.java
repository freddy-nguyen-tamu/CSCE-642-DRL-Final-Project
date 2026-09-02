package edu.tamu.cscedrl.visualizer;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.autoconfigure.mongo.MongoAutoConfiguration;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication(exclude = MongoAutoConfiguration.class)
@EnableScheduling
public class VisualizerApplication {
    public static void main(String[] args) {
        SpringApplication.run(VisualizerApplication.class, args);
    }
}


