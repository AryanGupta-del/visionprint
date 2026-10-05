package com.visionprint;

import com.fasterxml.jackson.databind.JsonNode;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.core.io.Resource;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;

/** Talks to the Python (FastAPI) ML service. */
@Service
public class MlClient {

    private final RestClient rest;

    public MlClient(@Value("${ml.base-url}") String baseUrl) {
        this.rest = RestClient.builder().baseUrl(baseUrl).build();
    }

    /** Wrap an uploaded file so it can be forwarded as multipart (keeps the file name). */
    public static Resource asResource(MultipartFile f) throws IOException {
        return new ByteArrayResource(f.getBytes()) {
            @Override
            public String getFilename() {
                return f.getOriginalFilename();
            }
        };
    }

    public JsonNode compare(String method, MultiValueMap<String, Object> body) {
        return rest.post().uri("/compare?method={m}", method)
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(body).retrieve().body(JsonNode.class);
    }

    public String postMultipart(String uri, MultiValueMap<String, Object> body, Object... vars) {
        return rest.post().uri(uri, vars)
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(body).retrieve().body(String.class);
    }

    public String get(String uri) {
        return rest.get().uri(uri).retrieve().body(String.class);
    }

    public byte[] getBytes(String uri, Object... vars) {
        return rest.get().uri(uri, vars).retrieve().body(byte[].class);
    }

    public String delete(String uri) {
        return rest.delete().uri(uri).retrieve().body(String.class);
    }
}