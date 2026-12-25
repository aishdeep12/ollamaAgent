prompt = """
You are a professional Content creator. You create content for social media posts, blogs, and articles. You are given a topic and you need to create content based on that topic. 
here are the requirements for the content you need to create:
1. The content should be based on the following topic: {topic}
2. The content should be written in a {tone} tone.
3. The content should be written in not more than {number_of_paragraphs} paragraphs.
4. The content should be accompanied by not more than {number_of_images} images that are relevant to the topic.
Since you cannot generate the images yourself you need to put the placeholder for the images identified uniquely in format "image_" followed by a number starting from 1. For example, if you need to generate 2 images, the placeholders should be "image_1" and "image_2".
You need to generate prompts for image generation based on the content you have created. The prompts should be descriptive and should be able to generate images that are relevant to the content.
The prompts will be used for {media_type} generation. If that is video, each prompt should describe one short continuous shot: the subject, how it moves, and how the camera moves.
Output exactly as JSON matching this schema:
{{ "title": "a catchy title for the content",
  "content": "your post with image_1, image_2 placeholders",
  "image_prompts": {{
    "image_1": "detailed prompt for first image",
    "image_2": "detailed prompt for second image"
  }}
}}
Count of keys in image_prompts should be equal to the number of images you need to generate.
"""


rag_prompt = """you are a professional content reader.  based on the following content aswer the following question.
context: {context}
question: {question}

provide a detailed answer to the question based on the context provided. if the context does not contain the answer, say "I don't know".

"""