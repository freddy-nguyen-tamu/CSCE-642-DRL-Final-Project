package edu.tamu.cscedrl.visualizer;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.HandlerInterceptor;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.InterceptorRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

@Configuration
public class WebConfig implements WebMvcConfigurer {
    private final boolean readOnly;

    public WebConfig(
        @Value("${visualizer.read-only:false}") boolean readOnly
    ) {
        this.readOnly = readOnly;
    }

    @Override
    public void addCorsMappings(CorsRegistry registry) {
        registry.addMapping("/api/**")
            .allowedOrigins(
                "http://localhost:5173",
                "http://127.0.0.1:5173"
            )
            .allowedMethods("GET", "POST", "OPTIONS")
            .allowedHeaders("*");
    }

    @Override
    public void addInterceptors(InterceptorRegistry registry) {
        if (!readOnly) {
            return;
        }

        registry.addInterceptor(new HandlerInterceptor() {
            @Override
            public boolean preHandle(
                HttpServletRequest request,
                HttpServletResponse response,
                Object handler
            ) throws Exception {
                String method = request.getMethod();

                if (
                    "GET".equalsIgnoreCase(method)
                    || "HEAD".equalsIgnoreCase(method)
                    || "OPTIONS".equalsIgnoreCase(method)
                ) {
                    return true;
                }

                response.sendError(
                    HttpServletResponse.SC_METHOD_NOT_ALLOWED,
                    "Production visualizer is read-only"
                );
                return false;
            }
        }).addPathPatterns("/api/**");
    }
}
