package com.visionprint;

import com.fasterxml.jackson.databind.JsonNode;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClientResponseException;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api")
@CrossOrigin(origins = "*")
public class ApiController {

    private final MlClient ml;
    private final ComparisonRepository repo;

    public ApiController(MlClient ml, ComparisonRepository repo) {
        this.ml = ml;
        this.repo = repo;
    }

    // ---------- compare two images (and save the result in PostgreSQL) ----------
    @PostMapping("/compare")
    public JsonNode compare(@RequestParam("image1") MultipartFile image1,
                            @RequestParam("image2") MultipartFile image2,
                            @RequestParam(value = "method", defaultValue = "agent") String method)
            throws IOException {

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("image1", MlClient.asResource(image1));
        body.add("image2", MlClient.asResource(image2));

        JsonNode res = ml.compare(method, body);

        ComparisonRecord rec = new ComparisonRecord();
        rec.image1Name = image1.getOriginalFilename();
        rec.image2Name = image2.getOriginalFilename();
        rec.methodRequested = method;
        rec.verdict = res.path("verdict").asText();
        rec.score = res.has("final_score") ? res.get("final_score").asDouble()
                                           : res.path("score").asDouble();
        List<String> used = new ArrayList<>();
        if (res.has("methods_used")) res.get("methods_used").forEach(n -> used.add(n.asText()));
        else used.add(method);
        rec.methodsUsed = String.join(", ", used);
        String ex = res.path("explanation").asText("");
        rec.explanation = ex.length() > 1900 ? ex.substring(0, 1900) : ex;
        repo.save(rec);

        return res;
    }

    @GetMapping("/history")
    public List<ComparisonRecord> history() {
        return repo.findTop50ByOrderByIdDesc();
    }

    // ---------- library + visual search (forwarded to the ML service) ----------
    @PostMapping("/library/add")
    public ResponseEntity<String> libraryAdd(@RequestParam("images") List<MultipartFile> images)
            throws IOException {
        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        for (MultipartFile f : images) body.add("images", MlClient.asResource(f));
        return json(ml.postMultipart("/library/add", body));
    }

    @GetMapping("/library")
    public ResponseEntity<String> library() {
        return json(ml.get("/library"));
    }

    @GetMapping("/library/thumb/{id}")
    public ResponseEntity<byte[]> thumb(@PathVariable int id) {
        return ResponseEntity.ok().contentType(MediaType.IMAGE_JPEG)
                .body(ml.getBytes("/library/thumb/{id}", id));
    }

    @DeleteMapping("/library")
    public ResponseEntity<String> clearLibrary() {
        return json(ml.delete("/library"));
    }

    @PostMapping("/search")
    public ResponseEntity<String> search(@RequestParam("image") MultipartFile image,
                                         @RequestParam(value = "k", defaultValue = "5") int k)
            throws IOException {
        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("image", MlClient.asResource(image));
        return json(ml.postMultipart("/search?k={k}", body, k));
    }

    // ---------- error handling ----------
    @ExceptionHandler(RestClientResponseException.class)   // ML service returned 4xx/5xx
    public ResponseEntity<String> upstreamError(RestClientResponseException e) {
        return ResponseEntity.status(e.getStatusCode())
                .contentType(MediaType.APPLICATION_JSON).body(e.getResponseBodyAsString());
    }

    @ExceptionHandler(ResourceAccessException.class)       // ML service is not running
    public ResponseEntity<Map<String, String>> mlDown(ResourceAccessException e) {
        return ResponseEntity.status(503).body(Map.of("detail",
                "ML service is not reachable. Start it: uvicorn app.main:app --port 8000"));
    }

    private static ResponseEntity<String> json(String s) {
        return ResponseEntity.ok().contentType(MediaType.APPLICATION_JSON).body(s);
    }
}