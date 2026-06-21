# Instructions

Read this post https://www.lesswrong.com/posts/tDJWZLQNN7poqCwKa/test-your-best-methods-on-our-hard-cot-interp-tasks. This gives details on training schemes for white box linear probes, sae probes, attention probes etc. 

in the cot-proxy-tasks you can find the datasets for all the tasks. For now, we will hill-climb on task 1. You can find the datasets for the train and val set for the training prompts here cot-proxy-tasks/datasets/1/prompts/train and then the responses here cot-proxy-tasks/datasets/1/qwen-3-32b/train. 

Use UV for package management


In the blogpost, for the linear probe they only did last-token hidden activation. Could you try making a linear probe instead on the mean of the last 5 hidden activations. Also, check this paper out https://arxiv.org/pdf/2601.11516. I want you to implemement the mlp probe as well for now. For the mlp just try last-token hidden activation for now. Also, make an eval script that will eval the best trained probe(sweeped over L2 regularization learning rate and layer)on the in dist test set and output the g_mean^2(also auc). then also make one for the ood test set.

Dont run any code for now, I am not on a gpu. Just create the code for now.